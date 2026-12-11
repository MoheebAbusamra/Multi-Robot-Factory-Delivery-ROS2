# Sources of adapted code

Several parts of the code follow the course material (Labs 3, 4 and 7-9 and the course repositories). The code comments no longer name the labs, so this page records where each part comes from.

| Our file | Adapted from | What was taken |
|---|---|---|
| `factory_bot/navigation_hybrid.py` | `starters/lab09/hybrid.py` (HybridController), `arc_rl/baselines.make_gap_follow_policy` | Gap-following baseline and the hand-written stall rule with its constants (2 s window, 0.12 m, 0.55 m, 3 s hand-over, 12 per episode). Our changes: the 0.1 s decision period, 4 m clearance scale, sector-centre beam angles and the 0.45 m risk rule. |
| `test/test_hybrid_navigation.py` | `starters/lab09/tests/test_hybrid.py`; reference copies of the two files above | The test cases, and a parity test against the reference code with its own conventions. |
| `factory_bot/navigation_env.py` | `arc_rl/nav_core.py` (`build_observation`, `FastNavEnv` step, `downsample_scan`, `scale_action`, dense progress reward); `teaching/deep_q.py` | The 29-number observation, the action scaling, the kinematic step and reward, and the six discrete Double DQN actions. Our change: beams scaled over 4 m instead of 12 m. |
| `factory_bot/navigation_arenas.py` | `arc_rl/arenas.py` | The idea of seeded random arenas and the seed ranges (training 0-99, validation 500-509, test 1000-1009). The arena grammar is ours. |
| `factory_bot/train_navigation.py`, `factory_navigation_c/src/train.c`, `factory_navigation_rust/src/train.rs` | Lab 7 (`td_targets`, Double DQN settings), Lab 8 (`teaching/train_policy.py`, PPO settings) | The default hyperparameters (the "course settings" that PSO starts from). |
| `factory_bot/navigation_policies.py` (`swarm_target`) | Lab 4 extension (gap following) | Steering to the open gap nearest the goal. |
| `factory_bot/navigator.py` (`drive_mapless`) | the course's `policy_driver` | The conservative lidar proximity check for planner-free modes. |
| `factory_bot/icp.py`, `icp_localizer.py`, `launch/localization.launch.py` | Lab 4, `teaching/navigation.py` (`icp()`) | Scan-to-map ICP; `best_rigid_transform()` is the SVD method of `icp()`. |
| `factory_bot/controllers.py` | `starters/algorithms/control.py` (Lab 4) | PID and Pure Pursuit path following. |
| `factory_bot/planners.py`, `planning_grid.py` | Lab 4 manual and `planner_skeleton.py` | BFS, Dijkstra and A* on a cost grid, and the grid convention. |
| `factory_bot/track_sim.py` | Lab 4, `teaching.navigation` `follow` | A kinematic bench for comparing controllers. |
| `factory_bot/ogm.py`, `ogm_mapper.py`, `launch/map_from_bag.launch.py` | Lab 3 | Occupancy grid mapping with known poses, and the three-mapper comparison. |
| `factory_bot/mapping_check.py` | Lab 3 manual | Checking scans, odometry, the laser transform and the clock before tuning SLAM. |
| `config/slam_mapping.yaml` | `arc_nav/config/slam_toolbox.yaml` | The slam_toolbox settings; only the frame and topic names were changed. |
| `config/planning.yaml` (`ki`) | Lab 4 manual | Leaving the PID integral gain at 0. |

Algorithms from the literature (Double DQN, PPO, PSO) are cited in the report.
