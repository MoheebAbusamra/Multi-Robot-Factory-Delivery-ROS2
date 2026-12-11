# Remaining work for the reinforcement learning project

Status as of 11 December 2026. The course asks for two RL algorithms (we use Double DQN and PPO) compared in three scenarios: static obstacles, dynamic obstacles, and an emergency that changes the goal's priority. It also asks for a report and a presentation. The bonuses are multiple robots and the C language. Tuning 2-3 hyperparameters of one algorithm is optional but preferred, and PSO may be used for it.

The scenario definitions, the evaluation rules and the results so far are in [rl-scenarios.md](rl-scenarios.md). The version of this list from before the course email is in git (commit f66c5ba).

## Done

- **Two algorithms in three languages.** Double DQN and PPO in Python (Stable-Baselines3), C and Rust. Rust gives the same weights as C from the same seed.
- **Scenarios S1 static, S2 dynamic and S3 emergency** in the arena simulator, with tests. Existing results are unchanged (the regression fingerprint matches).
- **One-seed baseline.** Six policies, three scenarios, 640 test episodes each.
- **5-seed study.** Seeds 31-35 for Double DQN and PPO, in Python and C, written up in rl-scenarios.md. With five seeds, neither algorithm is significantly better in any scenario.
- **WSL setup and repeatability.** Training and tuning now run in WSL, many jobs at once. The whole seed study was rerun there: all 22 models have bit-identical weights and identical test outcomes to the VM's. Trained models are copied back to the VM for Gazebo.
- **Earlier work.** Lab 9 hybrid, PSO as an online controller, Gazebo tours of every mode, and the factory benchmark of the seed-31 policies (static factory only).
- **Factory tests in S1-S3** for all 40 seed models (untuned and tuned) and the classical baseline (`factory_scenarios`, 21 trips per scenario).
- **PSO tuning of both algorithms** (`tune_navigation`): three settings each, scored on validation only. Tuned models trained with seeds 31-35 in Python and C, plus Rust seed 31 (bit-identical to C). Tuned minus untuned on test and in the factory, and training curves, are in rl-scenarios.md.
- **Twelve switchable learned modes.** Double DQN and PPO, in Python, C and Rust, untuned and tuned (`*_tuned`), seed-31 models in `config/`, selectable per navigator, per fleet job or from the dashboard.
- **Fleet manager passes the controller on** (`send_job/call_emergency --controller`), and the Gazebo scripts are in `scripts/gazebo/`.
- **Gazebo S1-S3 with two robots** (`scripts/gazebo/gazebo_scenarios.sh`) and the model-switching run (`scripts/gazebo/switch_demo.sh`); results in `results/gazebo_scenarios/`. A* and the tuned Double DQN delivered all 3 S3 jobs, emergency included, on the first try, and the tuned PPO on 1 of its 4 S3 attempts (localization broke in 10 of 16 PPO attempts and 2 of 10 others; see rl-scenarios.md); and all 12 models switched in on a running robot (11 of 12 legs arrived).
- **Gazebo videos** (`VIDEO=1`, overhead camera `scripts/gazebo/overhead_camera.sdf`): one per run, delivered with the report, not in git.
- **Report draft** (Word, to be moved to LaTeX), with figures and tables generated from the result files.

## To do

1. **Presentation** (set aside for now).
2. **Commit and update the pull request** (only when asked). `results/` is ignored by git, so result files must be force-added.

## Optional extras

- **Policies trained in one scenario's arenas** (dynamic, or emergency with goal switches), compared with the ones trained in the mixed arenas.
- **A factory fine-tuned variant.** Train briefly on the factory map and report it separately, as trained on the test map.

## Known weaknesses (for the report's limitations and future work)

- **Goals behind long obstacles.** The policy sees only the current scan, so it dithers at long walls, conveyors and zones (partial observability). Possible fixes: stacked observations or a recurrent policy, and an arena curriculum with U-shaped traps.
- **Collisions, especially PPO.** Train with the navigator's 0.35 m proximity stop in the loop, tune the clearance penalty, or add a safety shield.
- **Zones are soft.** Zones reach the policy only as virtual beams, and one hybrid trip spent 9 s inside a no-go zone. A hard zone check would fix this.
- **Simulator-to-Gazebo gap.** The simulator has no physics, lidar timing or localization error. Randomise these during training, or fine-tune in Gazebo. Our control period is 0.1 s; the course uses 0.05 s.
- **Stopping just short of the goal in Gazebo** (0.14-0.4 m against the 0.10 m tolerance). Not yet diagnosed.
- **The C and Python learners may differ in results.** The C Double DQN scored higher than Stable-Baselines3's over five seeds, but not conclusively (exploratory; see rl-scenarios.md); for PPO they do not differ significantly. Check advantage and observation normalisation, gradient clipping and log-std handling against Stable-Baselines3.
- **ICP localization gets lost in Gazebo** and sometimes never recovers: in 10 of 16 PPO attempts and 2 of 10 attempts of the other modes. The cause is not established. Some breaks happened while the Windows host was busy with training jobs (the simulator then fell from about 0.45x to 0.14x real time and lidar scans stopped arriving), but PPO's more abrupt turning may also make scan matching harder. The Gazebo scenario script stops such a run and repeats it; rl-scenarios.md lists every attempt.
- **Double DQN's course settings can collapse.** One of the two tuning seeds ended with a policy that reaches no goal, and one test seed's training curve collapses for a while before recovering. The tuned settings left no seed collapsed.
- **The lint tests (flake8, pep257)** were already failing before this work.
