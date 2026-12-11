# Comparing Double DQN and PPO in three scenarios

The course asks for two reinforcement learning algorithms, compared in three scenarios:

1. static obstacles only
2. with dynamic obstacles
3. an emergency, where the goal priorities change

This page fixes the scenarios, the episodes, the metrics and the statistics **before** any result is computed. The same rules apply to every policy and every backend.

## The two algorithms

- **Double DQN** (Lab 7). Stable-Baselines3 in Python, plus our own learners in C and Rust.
- **PPO** (Lab 8). The same three backends.

The C and Rust learners have so far produced identical weights from the same seed (checked by `benchmark_navigation`), so they are reported as one row when that holds.

Three other modes appear only as context, not as part of the comparison:

- **PSO** is an optimiser, not reinforcement learning. It is used later to tune hyperparameters.
- **Gap following** and the **Lab 9 hybrid** (see [navigation-mapping-modes.md](navigation-mapping-modes.md)).

## The three scenarios in the arena simulator

All three use the same held-out halls: the course's arena grammar with exactly two walkers per arena (`navigation_arenas.SCENARIO_GRAMMAR`). This grammar draws the same halls as the training grammar for every seed: the same walls, racks, machines, zones and pillars, checked for all 120 seeds. Only the walkers and the start/goal pairs differ, because pairs are kept clear of walking lines.

- **S1, static.** The scenario arenas with their walkers removed. The halls, start/goal pairs, headings and time limit are the same as in S2, so the walkers are the only difference between S1 and S2.
- **S2, dynamic.** The same arenas with their walkers. Each walker walks back and forth on a 2-5 m line at 0.20-0.40 m/s. There are two per arena; test arena 1004 has one, because placing the second gave up. The robot sees walkers only through its lidar, and touching one is a collision.
- **S3, emergency.** S2's arenas and walkers, plus a change of goal during the trip:
  1. The robot starts towards its routine goal (the pair's goal).
  2. At the switch time an emergency goal replaces it.
  3. When the robot reaches the emergency goal, the routine goal is restored.
  4. The mission succeeds when the routine goal is then reached too.

  **S3 schedule.** The schedule is fixed per episode, the same for every policy:
  - **Switch time.** Between 2 and 6 s, from a golden-ratio sequence. It is capped at the time needed for 40 % of the straight-line distance at the fleet's 0.25 m/s cruise speed, so the routine goal can never be reached before the switch.
  - **Emergency goal.** The goal of the next pair in the arena's list (k+1, k+2, ..., wrapping round) that lies at least 3 m from the routine goal and 2 m from the start. `_place_pairs` draws every pair point from the hall's single largest connected free region (robot radius inflated, zones and racks blocked), clear of walking lines, so the emergency goal is always reachable from the start and the routine goal from the emergency goal.
  - **Time limit.** 1,200 steps (120 s) for the whole mission. S1 and S2 keep the 600 steps (60 s) of training.

  **Who decides the priority.** The policy is unchanged and goal-conditioned: it is always told the current goal. Dropping the routine goal for the emergency is the scheduler's decision, as in the fleet's scheduler (emergency > urgent > routine, and a busy robot can be interrupted). The arena test measures how well each algorithm handles the sudden change of goal. The fleet run in Gazebo (planned, below) tests the scheduler's decision itself.

  **Reward.** The reward stays the course's, for later training with goal switches. Progress is measured towards the current goal, taken after the switch so a switch gives no jump. An emergency goal earns +60 without ending the episode.

## Episodes

- **Splits.** Validation arenas 500-509 are used for every choice, including hyperparameter tuning. Test arenas 1000-1009 are run once per final configuration and are the reported numbers.
- **Episodes per split.** All 64 start/goal pairs of each arena: 640 per split, half of them with the straight line blocked. The previous results used 20 pairs per arena (200 episodes). 640 narrows the intervals by about 44 % (√(200/640) ≈ 0.56).
- **Headings and walker phases.** They come from the same fixed sequences as before (`evaluation_episodes`), so every policy and backend drives exactly the same episodes.

## Metrics

- **Every scenario:**
  - success rate
  - collision rate, split into walls and machines, zones and walkers
  - timeout rate
  - mean time of the successful episodes
- **S2 and S3:** the share of episodes in which a walker came within 1.0 m of the robot (centre to centre; contact is at 0.5 m). It shows how often the dynamic obstacles actually mattered.
- **S3:**
  - emergency reached rate
  - mean response time, from the switch to arrival at the emergency goal
  - mission success rate: both goals, in order

## Statistics

- **Intervals.** Every rate gets a Wilson 95 % interval over its episodes (single-seed baseline tables only).
- **Comparisons between configurations.** For the 5-seed study, each configuration's success rate is the mean over its 5 training seeds, with a Student t 95 % interval (4 degrees of freedom). A difference between two configurations (Double DQN − PPO, C − Python, tuned − untuned) is the difference of the two means, with a pooled two-sample t 95 % interval (8 degrees of freedom). The training seed is the unit, not the episode, because the 640 episodes of one model are not independent samples of training. No paired per-episode test was run, and no correction for multiple comparisons is applied: with about 40 comparisons, intervals that only just exclude zero are exploratory. Overlapping intervals do not by themselves mean there is no difference.
- **Times.** Mean trip time and S3 response time are averaged over the episodes that succeeded, so they are not comparable between policies with very different success or reach rates.
- **Current policies.** Each was trained with one seed, so its intervals show episode-to-episode variation only, not training variation.
- **Final comparison.** It uses 5 training seeds (31-35) per algorithm, in Python and in C. Seed 31 is the set of policies shipped in `config/`; seeds 32-35 are trained with the same settings (3 M transitions). Each model is tested once in S1-S3 on all 640 test episodes. The report gives the mean success over the seeds with a 95 % Student t interval, and Double DQN minus PPO with a pooled two-sample t interval (seeds are independent training runs).
- **Rust.** Rust and C have produced identical weights from the same seed (checked again for seeds 31 and 32 by `seed_study --parity`), so Rust is trained for seed 32 only, as a check, and shares C's results.
- **Tuning.** PSO tuning of 3 hyperparameters of each of the two algorithms, using the C learner, uses validation arenas only. The tuned and untuned versions are then compared on test in all three scenarios.

## Baseline results (one training seed)

These are the existing policies, trained once each (seed 31, 3 M transitions) in the mixed grammar, then tested unchanged in all three scenarios. They come from `benchmark_navigation --scenarios` (`results/phase2/navigation_comparison/scenarios.json`). They describe the shipped policies; the comparison of the algorithms is the 5-seed study in the next section, which overturns some of the findings below.

The C and Rust learners gave identical results in every cell, so they share one row.

**Test arenas 1000-1009.** Each cell covers 640 episodes. Rates are success % with the 95 % Wilson interval.

| Policy | S1 static | S2 dynamic | S3 mission (both goals) | S3 emergency goal reached | S3 response |
|---|---|---|---|---|---|
| Double DQN, Python | 55.2 [51.3-59.0] | 49.8 [46.0-53.7] | 23.0 [19.9-26.4] | 42.8 % | 29.7 s |
| Double DQN, C / Rust | 62.3 [58.5-66.0] | 56.1 [52.2-59.9] | 24.4 [21.2-27.8] | 45.6 % | 29.0 s |
| PPO, Python | 61.1 [57.3-64.8] | 53.4 [49.6-57.3] | 25.5 [22.2-29.0] | 46.9 % | 28.4 s |
| PPO, C / Rust | 56.9 [53.0-60.7] | 49.8 [46.0-53.7] | 17.5 [14.8-20.6] | 34.2 % | 25.4 s |

How the failures split, as % of the test episodes. The number in brackets counts collisions with walkers:

| Policy | Collisions S1 | Collisions S2 | Collisions S3 | Timeouts S1 | Timeouts S2 | Timeouts S3 | Walker within 1 m, S2 |
|---|---|---|---|---|---|---|---|
| Double DQN, Python | 7.0 | 18.9 (80) | 33.6 (137) | 37.8 | 31.2 | 43.4 | 27.7 |
| Double DQN, C / Rust | 5.9 | 20.0 (84) | 37.2 (144) | 31.7 | 23.9 | 38.4 | 27.0 |
| PPO, Python | 14.7 | 26.7 (79) | 50.2 (154) | 24.2 | 19.8 | 24.4 | 26.4 |
| PPO, C / Rust | 16.7 | 28.8 (78) | 47.7 (108) | 26.4 | 21.4 | 34.8 | 27.0 |

The validation arenas (500-509) show the same pattern, with success 0.5-9.4 points higher; the numbers are in the JSON.

What the baseline shows:

- **Walkers cost 5-8 points of success.** A walker came within 1 m in about 27 % of the S2 episodes, and walker contact ended 12-13 % of them. Timeouts also fall from S1 to S2, probably because a walker collision ends some episodes that would otherwise have timed out (not yet checked episode by episode).
- **The emergency is the hard scenario.** Only 34-47 % of the robots reach the emergency goal, and those that do take 25-30 s. Only 17-26 % of the missions succeed. The successful S3 missions take more than twice as long as S1/S2 trips, which gives the walkers more chances, and collisions almost double. PPO in C/Rust has the shortest response time only because it reaches the emergency goal least often.
- **The two algorithms fail differently, with every backend and in every scenario.** PPO collides two to three times as often as Double DQN in S1. Double DQN times out more: it hesitates where PPO pushes on.
- **Which algorithm succeeds more depends on the backend.** In Python PPO leads in every scenario; in C/Rust Double DQN does. PPO in C/Rust in S3 is clearly the weakest of all. The intervals of the other pairs overlap, which does not show they are equal; the 5-seed study below settles it (no paired per-episode test was run).
- **The same algorithm differs by up to 8 points between its Python and C/Rust training runs.** One training seed per configuration cannot separate the algorithm from training luck. That is why the final comparison retrains each configuration with 5 seeds.

## Final comparison: 5 training seeds

Double DQN and PPO were each trained with seeds 31-35, in Python (Stable-Baselines3) and in C, with 3 M transitions in the mixed grammar. Each model was then tested unchanged on the 640 test episodes of S1, S2 and S3: 20 models and 38,400 test episodes. Rust was trained for seed 32 only. Its weights equal C's for both algorithms, as they did for seed 31, so Rust shares C's rows. The numbers come from `seed_study` (`results/phase2/seed_study/seed_study.json`, with each model's per-episode outcomes in `runs/`).

**Repeatability.** The whole study ran twice: on the VM, and from scratch in WSL on another machine with the same package versions. All 22 models came out with bit-identical weights and the same outcome in every test episode.

**Success %.** Mean over the 5 seeds ± the half-width of the 95 % t interval (t = 2.776, 4 degrees of freedom). The worst and best seed are in brackets.

| Policy | S1 static | S2 dynamic | S3 mission (both goals) | S3 emergency goal reached |
|---|---|---|---|---|
| Double DQN, Python | 52.7 ± 13.5 (36.9-65.3) | 48.9 ± 9.0 (40.6-57.5) | 18.2 ± 8.7 (8.6-26.4) | 39.4 ± 8.4 |
| Double DQN, C / Rust | 65.6 ± 7.2 (57.7-72.8) | 57.8 ± 5.8 (51.7-64.5) | 27.2 ± 7.2 (20.9-36.6) | 47.5 ± 7.1 |
| PPO, Python | 61.9 ± 8.1 (50.9-67.0) | 53.2 ± 6.4 (44.5-58.1) | 23.2 ± 5.5 (15.5-26.4) | 43.5 ± 6.9 |
| PPO, C / Rust | 66.1 ± 7.5 (56.9-71.7) | 55.7 ± 5.2 (49.8-60.3) | 24.2 ± 6.2 (17.5-31.4) | 42.8 ± 7.2 |

**Double DQN minus PPO.** Success points, with the pooled two-sample t interval (8 degrees of freedom):

| Backend | S1 static | S2 dynamic | S3 mission |
|---|---|---|---|
| Python | -9.3 ± 13.1 | -4.3 ± 9.2 | -5.0 ± 8.6 |
| C / Rust | -0.5 ± 8.6 | +2.1 ± 6.4 | +3.1 ± 7.9 |

**How the failures split.** Percent of the test episodes, mean ± 95 % t half-width:

| Policy | Collisions S1 | Collisions S2 | Collisions S3 | Timeouts S1 | Timeouts S2 | Timeouts S3 |
|---|---|---|---|---|---|---|
| Double DQN, Python | 15.6 ± 9.4 | 26.5 ± 8.6 | 46.4 ± 15.7 | 31.8 ± 14.2 | 24.5 ± 10.3 | 35.5 ± 14.8 |
| Double DQN, C / Rust | 9.5 ± 6.2 | 22.2 ± 6.1 | 39.2 ± 11.7 | 24.9 ± 11.4 | 20.0 ± 9.7 | 33.5 ± 14.7 |
| PPO, Python | 15.5 ± 4.3 | 27.7 ± 5.7 | 48.2 ± 8.3 | 22.6 ± 12.3 | 19.2 ± 11.6 | 28.7 ± 13.7 |
| PPO, C / Rust | 16.1 ± 2.1 | 29.0 ± 2.9 | 51.0 ± 4.2 | 17.8 ± 7.7 | 15.3 ± 6.1 | 24.8 ± 9.3 |

**Success % of each model.** The five values are training seeds 31 / 32 / 33 / 34 / 35:

| Policy | S1 static | S2 dynamic | S3 mission |
|---|---|---|---|
| Double DQN, Python | 55.2 / 47.5 / 36.9 / 65.3 / 58.4 | 49.8 / 42.7 / 40.6 / 57.5 / 54.1 | 23.0 / 14.2 / 8.6 / 26.4 / 18.6 |
| Double DQN, C / Rust | 62.3 / 72.8 / 67.2 / 68.0 / 57.7 | 56.1 / 64.5 / 58.4 / 58.3 / 51.7 | 24.4 / 36.6 / 26.4 / 28.0 / 20.9 |
| PPO, Python | 61.1 / 67.0 / 66.1 / 50.9 / 64.5 | 53.4 / 58.1 / 55.6 / 44.5 / 54.2 | 25.5 / 26.4 / 24.2 / 15.5 / 24.2 |
| PPO, C / Rust | 56.9 / 70.9 / 63.7 / 67.3 / 71.7 | 49.8 / 60.3 / 54.1 / 55.2 / 59.1 | 17.5 / 25.5 / 23.0 / 23.6 / 31.4 |

What the 5 seeds show:

- **Neither algorithm succeeds significantly more, in any scenario or backend.** Every Double DQN minus PPO interval contains zero. The baseline's "PPO leads in Python, Double DQN in C" was training luck.
- **Training luck is large.** With the same algorithm and settings, the seed alone moves S1 success by 15-28 points. Double DQN in Python ranges from 36.9 % to 65.3 %. A comparison based on one training run per algorithm cannot be trusted.
- **In C, Double DQN collides significantly less than PPO in every scenario:** 6.6 ± 5.5, 6.8 ± 5.6 and 11.8 ± 10.3 points fewer in S1, S2 and S3. It times out more, but not significantly. In Python the two collide equally often (the differences are within 2 points). The baseline's "PPO collides two to three times as often" held for seed 31 only, so the "Double DQN hesitates, PPO pushes on" pattern holds only for the C learners.
- **The emergency is the hard scenario for both.** 39-48 % of the robots reach the emergency goal, only 18-27 % of the missions succeed, and collisions end 39-51 % of the S3 episodes.
- **The C Double DQN scored higher than Stable-Baselines3's (exploratory).** C minus Python, with the same pooled t interval: +12.9 ± 12.7 points in S1, +8.9 ± 8.9 in S2 and +9.1 ± 9.4 in S3. The intervals only just exclude zero in S1 and S2, and with about 40 comparisons and no correction for multiple testing this is exploratory, not an established difference. For PPO, C leads by 1.0-4.2 points, which is not significant. The spread between seeds does not differ significantly between C and Python (F-test, p = 0.25-0.89). The two implementations differ in details that have not yet been compared one by one (see Limitations and future work, below).
- **Conclusion.** For this task and training budget, the training seed, and possibly the implementation, matter more than the choice between Double DQN and PPO. The C Double DQN has the highest mean success in S2 and S3 (C PPO is 0.5 points higher in S1) and the fewest collisions of the untuned learners, but its lead over the others is not conclusive.

## The factory: S1-S3 on a map no policy was trained on

`factory_scenarios` drives all 21 station-to-station trips of the real factory map with the kinematic robot of `track_benchmark`: the same start, pose noise, speed and acceleration limits, ray-cast lidar beams, the navigator's front proximity stop and slow-down, and 240 s per trip.

- **S1 static:** the factory as it is. The planner-free trips match `track_benchmark`'s exactly (all 84 trips of the four seed-31 models, outcome and time).
- **S2 dynamic:** the forklift and the two workers of Gazebo's `obstacle_mover` walk their routes from `config/obstacles.yaml`, at the Gazebo models' sizes. As in Gazebo, they stop while a robot is close to where they are going. Touching one is a walker collision.
- **S3 emergency:** S2, plus an emergency 2-6 s into the trip. The robot goes to another station first (at least 3 m from the trip's goal and 2 m from its start), then resumes its trip. Success means both, in order, within 480 s.

The learned models drive as in the navigator's planner-free modes, with no route. The classical baseline follows an A* route with Pure Pursuit or PID. Like the navigator, it plans again around movers within 3 m once something has blocked it for 2 s. All 20 seed-study models ran (Rust shares C's weights), 21 trips per scenario each.

**Success % on the 21 trips.** Mean over the 5 seeds ± the 95 % t half-width; worst and best seed in brackets. The classical baseline is deterministic apart from the shared pose noise, so it ran once.

| Policy | S1 static | S2 dynamic | S3 mission (both goals) | S3 emergency goal reached |
|---|---|---|---|---|
| Double DQN, Python | 59.0 ± 30.6 (23.8-81.0) | 55.2 ± 24.9 (23.8-71.4) | 32.4 ± 25.9 (0.0-52.4) | 59.0 |
| Double DQN, C / Rust | 69.5 ± 26.0 (38.1-90.5) | 62.9 ± 23.8 (33.3-85.7) | 43.8 ± 23.0 (19.0-66.7) | 70.5 |
| PPO, Python | 60.0 ± 19.0 (38.1-81.0) | 55.2 ± 19.9 (28.6-71.4) | 29.5 ± 11.4 (14.3-38.1) | 54.3 |
| PPO, C / Rust | 61.0 ± 21.1 (38.1-76.2) | 57.1 ± 23.3 (28.6-71.4) | 43.8 ± 25.6 (19.0-61.9) | 62.9 |
| A* + Pure Pursuit | 100 | 95.2 | 85.7 | 90.5 |
| A* + PID | 100 | 100 | 81.0 | 90.5 |

**How the trips end.** Percent of trips, mean over the seeds:

| Policy | Collisions S1 / S2 / S3 | of which walkers, S2 / S3 | Timeouts S1 / S2 / S3 |
|---|---|---|---|
| Double DQN, Python | 17.1 / 29.5 / 41.9 | 6.7 / 11.4 | 23.8 / 15.2 / 25.7 |
| Double DQN, C / Rust | 12.4 / 17.1 / 32.4 | 3.8 / 3.8 | 18.1 / 20.0 / 23.8 |
| PPO, Python | 8.6 / 16.2 / 31.4 | 3.8 / 4.8 | 31.4 / 28.6 / 39.0 |
| PPO, C / Rust | 10.5 / 19.0 / 31.4 | 3.8 / 8.6 | 28.6 / 23.8 / 24.8 |
| A* + Pure Pursuit | 0 / 4.8 / 14.3 | 4.8 / 14.3 | 0 / 0 / 0 |
| A* + PID | 0 / 0 / 19.0 | 0 / 19.0 | 0 / 0 / 0 |

What the factory shows:

- **The map and planner win clearly.** A* with either controller reaches every S1 goal and 81-100 % in S2 and S3. The best learned configuration (C Double DQN) reaches 44-70 %. The learned policies see only the current scan and know nothing of the map, so they dither at long obstacles and time out, which the planner never does.
- **Double DQN and PPO are again not significantly different.** Double DQN minus PPO is +8.6 ± 27.8 points (C) and -1.0 ± 29.9 (Python) in S1, and within 6 points, with intervals of ±24-29, in S2 and S3. With only 21 trips per model, the factory intervals are about three times as wide as the arena ones.
- **The factory ranks the models much as the arenas do.** Across the 20 models, S1 success in the factory and on the test arenas correlates at 0.68. The weakest arena seeds are also the weakest here: Python Double DQN seed 33 reaches 5 of 21 trips, C Double DQN seed 35 reaches 8.
- **Moving obstacles and the emergency cost the learned policies more.** From S1 to S3 they lose 17-31 points, the classical baseline 14-19. The classical baseline's only failures in S2 and S3 are contacts with a forklift or worker (1 trip with Pure Pursuit in S2, 3-4 in S3). Its replanning avoids blocked routes, but it does not anticipate where a mover is going. These trips have not yet been examined one by one.
- **Every learned configuration reaches the emergency station on 54-71 % of the S3 trips**, but then often fails to finish the original trip.

## Hyperparameter tuning with PSO

`tune_navigation` tunes three settings of each algorithm with a particle swarm (8 particles, 6 iterations, inertia 0.7, cognitive and social 1.5, at most a quarter of each range per step). Particle 0 starts at the course settings. Each candidate trains the C learner for the full 3 M transitions with two seeds kept for tuning only (41, 42), and is scored by its mean success over S1-S3 on the validation arenas (500-509, 640 episodes each). The test arenas are never used. The settings keep Stable-Baselines3's names, so the same values then train the Python, C and Rust learners with seeds 31-35 (`seed_study --jobs ppo:c_tuned:32 ...`, `train_navigation --tuned`).

| Algorithm | Setting (search range) | Course | Tuned |
|---|---|---|---|
| Double DQN | learning_rate (1e-4 to 1e-3, log) | 3e-4 | 1.56e-4 |
| | exploration_fraction (0.1-0.9) | 0.7 | 0.63 |
| | target_update_interval (250-8000, log) | 1000 | 3179 |
| | **validation success** | **30.2 %** (seed 41: 60.3, seed 42: 0.0) | **68.2 %** (69.4, 67.0) |
| PPO | learning_rate (1e-4 to 1e-3, log) | 3e-4 | 3.57e-4 |
| | clip_range (0.1-0.35) | 0.2 | 0.103 |
| | ent_coef (1e-4 to 10^-1.5, log) | 0.005 | 0.0126 |
| | **validation success** | **56.3 %** (52.0, 60.6) | **66.6 %** (64.9, 68.2) |

With the course settings Double DQN collapsed completely on tuning seed 42 (no goal reached in any scenario); the tuned settings left no seed collapsed.

**The validation scores are selection-biased.** Each "tuned" score is the best of 48 candidates, each the mean of 2 training seeds, so it overstates the true gain. Double DQN's default (30.2 %) is the mean of one normal seed (60.3 %) and one collapsed seed (0.0 %). Tuning budget: 8 particles × 6 iterations × 2 seeds × 3 M transitions = 288 M transitions per algorithm (C learner). Whether tuning helps is judged on the test arenas below, not on these numbers.

**Tuned PPO explores with saturated actions.** The tuned entropy coefficient (0.0126, searched up to 10^-1.5 ≈ 0.032) drove the policy's log standard deviation to 2.35 and 2.46 (standard deviation about 10.5 and 11.7 on a normalised action range of ±1), against -0.56 and -0.55 (about 0.57) for the untuned PPO. Nearly every action sampled during training was therefore clipped to ±1, so tuned PPO trained with almost bang-bang exploration. Deployment and evaluation use the mean action, so nothing breaks at runtime, but it changes how the tuned PPO learned. Future tuning should cap the entropy coefficient (for example at 0.01) or bound the log standard deviation.

**Tuned minus untuned on the test arenas** (5 seeds each, success points with the pooled 95 % t interval):

| Learner | S1 static | S2 dynamic | S3 mission | Collisions S1 / S2 / S3 | Timeouts S1 / S2 / S3 |
|---|---|---|---|---|---|
| Double DQN, Python | +16.8 ± 11.9 | +12.8 ± 7.9 | +12.8 ± 8.2 | -3.6 / -2.7 / -0.4 | -13.2 / -10.2 / -12.4 |
| Double DQN, C / Rust | +1.1 ± 8.7 | +1.8 ± 6.4 | +1.5 ± 7.2 | +0.3 / +0.4 / +2.1 | -1.3 / -2.3 / -3.7 |
| PPO, Python | +10.1 ± 7.4 | +7.5 ± 5.8 | +8.0 ± 5.9 | -1.2 / +0.1 / +1.1 | -8.9 / -7.6 / -9.1 |
| PPO, C / Rust | +6.9 ± 6.5 | +5.4 ± 4.6 | +7.2 ± 5.3 | -0.1 / +0.6 / +1.8 | -6.8 / -6.0 / -8.9 |

Values are rounded half away from zero.

**Tuned success % on the test arenas and the factory trips** (mean over seeds 31-35 ± 95 % t half-width):

| Policy | Arenas S1 | Arenas S2 | Arenas S3 | Factory S1 | Factory S2 | Factory S3 |
|---|---|---|---|---|---|---|
| Double DQN, Python, tuned | 69.5 ± 4.8 | 61.8 ± 3.2 | 31.0 ± 4.6 | 88.6 ± 9.0 | 82.9 ± 14.2 | 59.0 ± 27.9 |
| Double DQN, C / Rust, tuned | 66.7 ± 7.6 | 59.6 ± 5.2 | 28.8 ± 4.7 | 84.8 ± 9.7 | 75.2 ± 10.6 | 53.3 ± 4.9 |
| PPO, Python, tuned | 72.0 ± 3.6 | 60.7 ± 2.7 | 31.2 ± 4.5 | 73.3 ± 17.0 | 67.6 ± 13.5 | 50.5 ± 15.4 |
| PPO, C / Rust, tuned | 73.1 ± 1.9 | 61.1 ± 1.8 | 31.4 ± 1.4 | 73.3 ± 17.5 | 66.7 ± 12.5 | 51.4 ± 11.4 |

What tuning shows:

- **Three of the four learners improved on test** (Python Double DQN, Python PPO and C PPO, in all three scenarios), by 5.4-16.8 points; these intervals exclude zero without a multiple-comparison correction. The C learner that the swarm actually tuned gained +1.1 ± 8.7 (Double DQN, S1, not significant) and +6.9 ± 6.5 (PPO, S1).
- **The gain comes from fewer timeouts** (6-13 points fewer for the three that improved); collisions did not change.
- **Seed-to-seed spread fell significantly only for C PPO**, in S1 and S3 (S1 half-width 7.5 to 1.9 points; F-test p = 0.022 and 0.014; Levene's test, which is more robust, is not significant). Other spreads changed, for example Python Double DQN's S1 half-width from 13.5 to 4.8, but not significantly with 5 seeds (F-test p = 0.07-0.92).
- **The Python-C gap closed**: tuned Python Double DQN (69.5 % in S1) is level with C (66.7 %).
- **The algorithms are still not significantly different**: tuned Double DQN minus PPO is -6.4 ± 6.5, -1.5 ± 4.6 and -2.6 ± 4.0 points in C and -2.6 ± 5.0, +1.1 ± 3.5 and -0.2 ± 5.3 in Python.
- **In the factory the tuned models are the best learned policies**, and the gap to A* shrank from 30-42 points to 11-27. Tuned minus untuned is significant only for Python Double DQN in S1 and S2 (+29.5 ± 26.5, +27.6 ± 23.9) and Python PPO in S3 (+21.0 ± 15.9).
- **The tuned C and Rust learners are bit-identical** (seed 31, both algorithms; `parity_s31.json`).

## Gazebo with two robots

Both robots drive at once in every scenario (the multi-robot bonus):

- **S1:** movers off. robot1 tours ASSEMBLY_B, ASSEMBLY_A and QC_LAB, while robot2 tours TOOL_CRIB, STORES and HOME_2.
- **S2:** the same, with the forklift and the workers moving.
- **S3:** two routine jobs go through the fleet manager (TOOL_CRIB to QC_LAB, ASSEMBLY_B to ASSEMBLY_A). 20 s after robot1 sets off with its cargo, `call_emergency STORES` is sent. The scheduler picks a robot, interrupts its job (keeping the cargo on board), and resumes the job after the emergency.

The fleet manager passes the chosen controller on to the navigators: `send_job ... --controller ppo_c`, `call_emergency ... --controller ppo_c`, or the fleet manager's `controller` parameter for every job. Each run starts a fresh simulator. If ICP localization breaks, the run stops and is repeated once; tuned PPO was also run as a second full batch. The first table shows the most recent attempt per mode and scenario; it is a demonstration (n = 1 per cell), not a ranking. The second table lists every attempt.

| Mode | S1 goals reached | S2 goals reached | S3 jobs delivered | S3 emergency |
| --- | --- | --- | --- | --- |
| A* + Pure Pursuit | 6 / 6 | 6 / 6 | 3 / 3 | robot1, 42.0 s |
| Double DQN (C), tuned | 5 / 6 | 5 / 6 | 3 / 3 | robot2, 48.1 s |
| PPO (C), tuned | 6 / 6 (try 2) | 6 / 6 | 3 / 3 (try 2) | robot1, 39.2 s |
| Double DQN (C) | 5 / 6 | localization broke | 2 / 3 | robot1, 47.8 s |
| PPO (C) | localization broke | localization broke | 1 / 2 routine (try 2) | not recorded in try 2 |

Emergency times are simulated seconds from the call. With the A* controller and the tuned Double DQN, the interrupted job was resumed and delivered. For tuned PPO this happened in 1 of its 4 S3 attempts; localization broke in the other 3.

**Every attempt** (batch = start time of the run; goals or jobs done out of those planned):

| Mode | Scenario | Batch | Try | Done | Localization broke |
| --- | --- | --- | --- | --- | --- |
| pure_pursuit | S1 | 05:03 | 1 | 6/6 | – |
| pure_pursuit | S2 | 05:10 | 1 | 6/6 | – |
| pure_pursuit | S3 | 05:15 | 1 | 3/3 | – |
| double_dqn_c | S1 | 05:27 | 1 | 5/6 | – |
| double_dqn_c | S2 | 05:31 | 1 | 0/6 | yes (ICP lost) |
| double_dqn_c | S2 | 05:36 | 2 | 0/6 | yes (ICP lost) |
| double_dqn_c | S3 | 05:50 | 1 | 2/3 | – |
| ppo_c | S1 | 05:57 | 1 | 3/6 | yes (ICP lost) |
| ppo_c | S1 | 06:05 | 2 | 3/6 | yes (lidar scans stopped) |
| ppo_c | S2 | 06:13 | 1 | 2/6 | yes (ICP lost) |
| ppo_c | S2 | 06:20 | 2 | 3/6 | yes (lidar scans stopped) |
| ppo_c | S3 | 06:26 | 1 | 1/3 | yes (ICP lost) |
| ppo_c | S3 | 06:40 | 2 | 1/2 | – |
| ppo_c_tuned | S1 | 12:29 | 1 | 6/6 | – |
| ppo_c_tuned | S2 | 12:35 | 1 | 4/6 | yes (ICP lost) |
| ppo_c_tuned | S2 | 12:43 | 2 | 6/6 | – |
| ppo_c_tuned | S3 | 12:55 | 1 | 1/3 | yes (lidar scans stopped) |
| ppo_c_tuned | S3 | 13:00 | 2 | 2/3 | yes (lidar scans stopped) |
| double_dqn_c_tuned | S1 | 13:47 | 1 | 5/6 | – |
| double_dqn_c_tuned | S2 | 13:59 | 1 | 5/6 | – |
| double_dqn_c_tuned | S3 | 14:09 | 1 | 3/3 | – |
| ppo_c_tuned | S1 | 14:16 | 1 | 3/6 | yes (lidar scans stopped) |
| ppo_c_tuned | S1 | 14:25 | 2 | 6/6 | – |
| ppo_c_tuned | S2 | 14:33 | 1 | 6/6 | – |
| ppo_c_tuned | S3 | 14:44 | 1 | 2/3 | yes (ICP lost) |
| ppo_c_tuned | S3 | 14:52 | 2 | 3/3 | – |

**Localization breaks per mode:**

| Mode | Attempts | Localization broke |
| --- | --- | --- |
| pure_pursuit | 3 | 0 |
| double_dqn_c | 4 | 2 |
| double_dqn_c_tuned | 3 | 0 |
| ppo_c | 6 | 5 |
| ppo_c_tuned | 10 | 5 |

Localization broke in 10 of 16 PPO attempts and 2 of 10 attempts of the other modes. The cause is not established: half of the PPO breaks (5 of 10) are "lidar scans stopped arriving", which points at the simulator or its ROS bridge under load, but PPO's faster, more abrupt turning may also make scan matching harder. `scripts/phase2/scenario_report.py` prints both tables from `results/phase2/gazebo_scenarios/gazebo_scenarios.csv`.

**Switching models while running** (`scripts/phase2/switch_demo.sh`). One simulator ran while robot1 drove between TOOL_CRIB and STORES, one leg per model. Before each leg the running navigator was switched with `ros2 param set /robot1/navigator controller MODE`, and the navigator reported the new mode for every goal. **All 12 models switched in, and 11 of 12 legs arrived** in 24-31 s. Double DQN (C) with the course settings was blocked too long.

**Videos.** `VIDEO=1` adds a camera above the factory (`scripts/phase2/overhead_camera.sdf`) with Gazebo's camera video recorder. `gazebo_scenarios.sh` and `switch_demo.sh` then save one MP4 per run in `results/phase2/gazebo_scenarios/videos/`. The videos are in simulated time, so they play at real speed.

```bash
VIDEO=1 scripts/phase2/gazebo_scenarios.sh double_dqn_c_tuned ppo_c_tuned   # S1-S3 -> results/phase2/gazebo_scenarios/
VIDEO=1 scripts/phase2/switch_demo.sh double_dqn ppo_c_tuned ...           # one leg per mode
```

Every learned model can be chosen in Gazebo: Double DQN and PPO, each in Python, C and Rust, untuned or PSO-tuned (12 modes, plus their Lab 9 hybrids). Choose one with the navigator's `controller` parameter, the dashboard's navigation settings, or per job as above.

## Limitations and future work

- **Goals behind long obstacles.** The policy sees only the current scan, so it dithers at long walls, conveyors and zones (partial observability). Possible fixes: stacked observations or a recurrent policy, and an arena curriculum with U-shaped traps.
- **Collisions, especially PPO.** Train with the navigator's 0.35 m proximity stop in the loop, tune the clearance penalty, or add a safety shield.
- **Zones are soft.** Zones reach the policy only as virtual beams, and one hybrid trip spent 9 s inside a no-go zone. A hard zone check would fix this.
- **Simulator-to-Gazebo gap.** The simulator has no physics, lidar timing or localization error. Randomise these during training, or fine-tune in Gazebo. Our control period is 0.1 s; the course uses 0.05 s.
- **Stopping just short of the goal in Gazebo** (0.14-0.4 m against the 0.10 m tolerance). Not yet diagnosed.
- **The C and Python learners may differ in results.** The C Double DQN scored higher than Stable-Baselines3's over five seeds, but not conclusively (exploratory); for PPO they do not differ significantly. Check advantage and observation normalisation, gradient clipping and log-std handling against Stable-Baselines3.
- **ICP localization gets lost in Gazebo** and sometimes never recovers: in 10 of 16 PPO attempts and 2 of 10 attempts of the other modes. The cause is not established. Some breaks happened while the Windows host was busy with training jobs (the simulator then fell from about 0.45x to 0.14x real time and lidar scans stopped arriving), but PPO's more abrupt turning may also make scan matching harder. The Gazebo scenario script stops such a run and repeats it; the Gazebo section above lists every attempt.
- **Double DQN's course settings can collapse.** One of the two tuning seeds ended with a policy that reaches no goal, and one test seed's training curve collapses for a while before recovering. The tuned settings left no seed collapsed.

Possible extensions:

- **Policies trained in one scenario's arenas** (dynamic, or emergency with goal switches), compared with the ones trained in the mixed arenas.
- **A factory fine-tuned variant.** Train briefly on the factory map and report it separately, as trained on the test map.

## Reproduce

```bash
ros2 run factory_bot benchmark_navigation --scenarios     # -> results/phase2/navigation_comparison/scenarios.json
# training-seed study (about 2.5 h as two queues on the 6-core VM, 40 min as 10 parallel jobs in WSL;
# finished work is skipped on a restart)
python3 -m factory_bot.seed_study --jobs double_dqn:sb3:32 ppo:c:32 ...   # train if missing, test in S1-S3
python3 -m factory_bot.seed_study --parity 31 32 --summary                # -> results/phase2/seed_study/seed_study.json
# training in one scenario's arenas instead of the mixed grammar (emergency: Python only)
ros2 run factory_bot train_navigation --algorithm ppo --scenario dynamic --output /tmp/ppo_dynamic.zip
ros2 run factory_bot train_navigation --algorithm ppo --backend c --scenario static --output /tmp/ppo_static_c.npz
```

The policies compared so far were all trained in the mixed grammar (0-2 walkers per arena, no goal switches) and are tested unchanged in all three scenarios.
