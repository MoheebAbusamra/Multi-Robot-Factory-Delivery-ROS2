# What is left for a complete reinforcement learning implementation

Status as of 9 December 2026. The figures come from [navigation-mapping-modes.md](navigation-mapping-modes.md).

## Where it stands

- **Algorithms.** Double DQN (Lab 7), PPO (Lab 8) and PSO run in Python, C and Rust. The C and Rust versions pick identical actions from identical inputs.
- **Lab 9 hybrid.** Gap following with each policy taking over, plus the one justified change (the 0.45 m risk rule).
- **Training.** Random arenas, with seeds split as in the course: training 0-99, validation 500-509, test 1000-1009.
- **Evaluation.** Validation and test arenas, a noisy and delayed run, the factory transfer test and Gazebo tours. 322 unit tests pass.
- **Results in brief:**
  - The policies alone reach 104-133 of 200 test episodes.
  - Alone, they reach 2-3 of the 5 Gazebo stations.
  - 7 of the 9 hybrids reached all 5 stations.
  - A\* with Pure Pursuit reaches all of them.

Note that PSO is not reinforcement learning: it optimises each action online and is never trained. The course lists it as an optimiser too, so the items below about training apply to Double DQN and PPO.

## What is missing, most important first

### 1. More than one training seed

Every policy was trained once. That makes the gaps between Python, C and Rust, and between PPO and Double DQN, impossible to tell apart from luck. For example, the C PPO reaches 105 test goals and Stable-Baselines3's reaches 133, from the same settings. The PPO hybrid's Gazebo tour also gave 4/5, then 3/5 on a rerun.

- Train at least 5 seeds per algorithm and backend.
- Report the mean and a 95 % interval for reached, collisions and timeouts.
- Cost: one set of six 3-million-transition runs took about 58 minutes of compute (Double DQN 1,060 + 481 + 482 s, PPO 710 + 341 + 420 s). Five seeds is about 5 hours, or about 2.5 hours running two at a time.

### 2. Memory, for goals behind long obstacles

The main failure everywhere is a goal behind a long obstacle or zone. The policy sees only the current scan, heads for the goal, and dithers along the obstacle: the course's partial observability problem. In the factory test this ends trips at the 4.4 m conveyor bar and at the QC_LAB and HAZARD_PRESS zones. In Gazebo, no policy alone reached ASSEMBLY_A.

- Give the policy memory: stack the last few observations, or use a recurrent policy such as sb3-contrib's `RecurrentPPO`.
- Add arenas with long walls and U-shaped traps, introduced gradually (a curriculum).

### 3. Fewer collisions

On the test arenas the policies collide in up to 57 of 200 episodes (C PPO), and the risk-rule hybrids in 22-51.

- Train with the navigator's safety checks in the loop (the 0.35 m proximity stop), so training matches what runs on the robot.
- Tune the clearance penalty on validation.
- Consider a safety shield that blocks unsafe actions.

### 4. Treat zones as a hard rule

Zones are shown to the policy as walls through the zone beams. Nothing forces a policy to respect them. In one kinematic factory trip, gap following + PPO spent 9 s inside a no-go zone.

- Add a hard zone check, as the navigator has for the proximity stop.

### 5. The gap between the training simulator and Gazebo

Training uses a fast kinematic simulator with 0.1 s steps. Gazebo adds physics, real lidar timing and ICP localization error.

- Randomise these during training (sensor noise, 0.1-0.2 s delay, speed and turn limits), or fine-tune in Gazebo.
- Match the course's 0.05 s control period, or keep 0.1 s and keep documenting the difference.

### 6. Stopping just short of the goal

In the planner-free Gazebo tour, the Python Double DQN and PPO stopped 0.2-0.4 m short of HOME_1. The PPO hybrid stopped 0.14 m short; arrival needs 0.10 m. Training uses the same 0.10 m, so a tolerance mismatch is not the cause. This has not been diagnosed.

- Log the actions near the goal.
- Check the slow-down to a quarter speed within 0.5 m.
- Consider a simple goal-seeking controller for the last 0.5 m.

### 7. Hyperparameter search

The learners use the course's settings (two layers of 64, γ 0.99, Adam 3e-4, 3 million transitions). Only the beam scale and the training budget were varied on validation.

- Search learning rate, entropy coefficient, network size, rollout length and the DQN target update interval on validation, for example with Optuna, at a fixed budget.
- Run test once at the end.

### 8. Check the native learners against Stable-Baselines3

The C and Rust learners differ from Stable-Baselines3 in their random numbers, and possibly in details:

- advantage normalisation
- observation normalisation
- gradient clipping
- log-standard-deviation handling

Item 1 shows whether the PPO gap is real. If it is, compare these details one by one.

### 9. Stronger Gazebo evaluation

Each mode drove one 5-leg tour, with movers off.

- Run several tours per mode.
- Use all station pairs.
- Turn movers on to test moving obstacles.
- Record contacts and success weighted by path length (SPL).

### 10. Reproducibility and housekeeping

- **Tour scripts are not in the repository.** They lived in `/tmp` on the VM, which is cleared on reboot: `start_sim.sh`, `run_tours.sh` and `lab9_tours.sh` (restart the simulator per tour, back up `results/gazebo_nav.csv`).
- **Localization.** ICP occasionally loses localization on the VM and never recovers. Twice this voided a tour that had to be rerun.
- **Training records.** Save training curves (TensorBoard logs) and pin package versions.
- **Lint.** The lint tests (flake8, pep257) were already failing at the earlier commit.

## Suggested order

1. Seeds (item 1). It turns every later comparison into a measurement.
2. Memory and the arena curriculum (item 2). It targets the largest failure.
3. Safety in the loop and hard zones (items 3 and 4).
4. Domain randomisation, or fine-tuning in Gazebo (item 5). Then repeat the Gazebo evaluation with the item 9 changes.
