<p align="center">
  <img src="docs/assets/hero.svg" alt="Lost in Cargo: two-robot factory delivery fleet" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white" alt="ROS 2 Jazzy">
  <img src="https://img.shields.io/badge/Gazebo-Harmonic-F08C2E" alt="Gazebo Harmonic">
  <img src="https://img.shields.io/badge/Python-3.12-1F6FC4?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/C-native-2F8F83?logo=c&logoColor=white" alt="C">
  <img src="https://img.shields.io/badge/Rust-native-1D2930?logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/Stable--Baselines3-DQN_%7C_PPO-3C4B57" alt="Stable-Baselines3">
  <img src="https://img.shields.io/badge/license-MIT-1F7A4D" alt="MIT">
</p>

<p align="center">
  <b>Two delivery robots, one factory, two ways to drive:</b><br>
  a planned A* route, or a neural policy that steers from lidar alone.
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-how-it-navigates">How it navigates</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-train-tune-and-evaluate">Train &amp; evaluate</a> ·
  <a href="docs/phase2/rl-scenarios.md">Full method</a>
</p>

---

## ✨ Highlights

- **A complete ROS 2 fleet.** Two differential-drive robots in a 16 × 14 m Gazebo factory, with a fleet manager, job priorities, emergencies, a traffic manager and a desktop dashboard.
- **Classical navigation.** ICP localization on the map, A\* / Dijkstra / BFS on an inflated grid, and Pure Pursuit or PID to follow the route.
- **Learned navigation, no map, no route.** Double DQN and PPO policies drive from 24 lidar beams, virtual zone beams and the goal's direction. A particle swarm (PSO) controller is included as a non-learning baseline.
- **Three implementations.** Every learner exists in Python (Stable-Baselines3), C and Rust. The C and Rust learners produce bit-identical weights and decide in 5–8 µs.
- **Rigorous evaluation.** Three scenarios (static, dynamic, emergency), held-out test halls, five training seeds per configuration and 95 % confidence intervals.
- **PSO hyperparameter tuning.** Three settings per algorithm, tuned on validation halls only, then re-tested on held-out halls.
- **12 swappable models.** Switch any robot between all learned models live with one `ros2 param set`.

---

## 🧭 How it navigates

### With a map

<p align="center"><img src="docs/assets/navigation-with-map.svg" alt="A* route on the inflated grid, followed with Pure Pursuit" width="100%"></p>

The classical driver plans on a grid where walls are grown by the robot's radius. A\* searches the grid (light blue), returns a route (dark blue), and Pure Pursuit chases a lookahead point along it. Anything not on the map makes the robot stop, look again and replan around it.

### Without a map

<p align="center"><img src="docs/assets/sensor-observation.svg" alt="What the learned policy sees: 24 lidar beams, virtual zone beams and the goal" width="100%"></p>

A learned policy gets no route. Every 0.1 s it sees **29 numbers**:

| Input | Count | Source |
|---|---:|---|
| Nearest hit in each 15° slice around the robot | 24 | Three lidars, merged with **virtual zone beams** so no-go zones look like walls |
| Goal distance | 1 | ICP pose on the map |
| Goal direction as sine and cosine | 2 | ICP pose on the map |
| Forward speed, turn rate | 2 | Wheel odometry |

It answers with a speed and a turn. The navigator keeps hard safety checks: no forward motion with anything closer than 0.35 m, and no reversing without a clear rear scan.

### How the policy learns

<p align="center"><img src="docs/assets/learning-loop.svg" alt="Reinforcement learning loop and reward" width="100%"></p>

Policies practise in procedurally generated factory-like halls: 100 for training, 10 for validation and 10 held out for testing. The real factory is never used for training, so every factory run is a test on an unseen layout.

### Two learners

<p align="center"><img src="docs/assets/two-learners.svg" alt="Double DQN and PPO compared" width="100%"></p>

---

## 🧪 Scenarios

<p align="center"><img src="docs/assets/scenarios.svg" alt="Static, dynamic and emergency scenarios" width="100%"></p>

Each scenario runs in three places: 640 episodes on held-out halls, 21 station-to-station trips on the real factory map, and live in Gazebo with **both robots driving at once**. In Gazebo the emergency goes through the fleet scheduler, which interrupts a busy robot.

---

## 📊 Results

<p align="center"><img src="docs/assets/results.svg" alt="Results on the factory map and held-out halls" width="100%"></p>

- **Double DQN vs PPO:** with five seeds, **neither is significantly better** in any scenario. The training seed alone moves success by up to 28 points.
- **Map beats memory-less learning:** on the real factory, A\* reaches 81–100 %. Learned policies stall behind long obstacles because they only see the current scan.
- **Tuning helps:** PSO-tuned settings add 5–17 points on held-out halls for three of the four learners, mostly by cutting timeouts.
- **Gazebo, two robots:** tuned PPO (C) reached 6/6 and 6/6 goals and delivered 3/3 jobs including the emergency; tuned Double DQN (C) 5/6, 5/6 and 3/3. Every attempt, including runs where ICP lost localization on an overloaded VM, is listed in [the full results](docs/phase2/rl-scenarios.md).

<details>
<summary><b>PSO-tuned hyperparameters</b></summary>

| Algorithm | Setting | Default | Tuned |
|---|---|---:|---:|
| Double DQN | `learning_rate` | 3.0e-4 | 1.56e-4 |
| Double DQN | `exploration_fraction` | 0.70 | 0.631 |
| Double DQN | `target_update_interval` | 1000 | 3179 |
| PPO | `learning_rate` | 3.0e-4 | 3.57e-4 |
| PPO | `clip_range` | 0.20 | 0.103 |
| PPO | `ent_coef` | 0.005 | 0.0126 |

Swarm: 8 particles × 6 iterations, inertia 0.7, cognitive and social 1.5. Each candidate is trained in C for 3 M transitions with two seeds and scored by mean validation success over the three scenarios. Validation success rose from 30.2 % to 68.2 % (Double DQN) and from 56.3 % to 66.6 % (PPO).

</details>

---

## 🚀 Quick start

### Requirements

- **Ubuntu 24.04** with a desktop session (the lidar uses Gazebo's renderer, so a display is needed even when the Gazebo window is hidden)
- **ROS 2 Jazzy** (desktop install) and **Gazebo Harmonic**
- About 4 CPU cores and 8 GB RAM; a virtual machine works with software rendering
- For the learned modes: `stable-baselines3` (brings `torch` and `gymnasium`), `pyswarms==1.3.0`, and the Rust toolchain (`cargo`)

### Install and build

Several tools save results to `~/factory_ws/results`, so clone into `~/factory_ws`:

```bash
git clone https://github.com/MoheebAbusamra/Multi-Robot-Factory-Delivery-ROS2.git ~/factory_ws
cd ~/factory_ws

source /opt/ros/jazzy/setup.bash
sudo apt update && sudo apt install -y python3-rosdep python3-colcon-common-extensions
sudo rosdep init 2>/dev/null; rosdep update
rosdep install --from-paths src --ignore-src -r -y

python3 -m pip install --user --break-system-packages stable-baselines3 pyswarms==1.3.0
command -v cargo || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

colcon build --symlink-install
source ./env.sh
```

> Run `source ~/factory_ws/env.sh` in every new terminal before any `ros2` command.

<details>
<summary>If <code>rosdep</code> cannot install something</summary>

```bash
sudo apt install -y ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-controllers \
  ros-jazzy-nav2-map-server ros-jazzy-nav2-lifecycle-manager ros-jazzy-nav2-msgs ros-jazzy-slam-toolbox \
  ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-rviz2 ros-jazzy-rosbag2-storage-mcap \
  python3-numpy python3-yaml python3-matplotlib python3-pygame python3-pil python3-pyqt5 python3-pytest
```

Nav2 is used only for the map file: `nav2_map_server` publishes `/map`, `nav2_lifecycle_manager` switches it on, and `nav2_msgs/LoadMap` swaps maps. Planning, steering, localization and fleet logic are this project's own code.

</details>

### Run

From a terminal **inside the Ubuntu desktop** (not plain SSH):

```bash
cd ~/factory_ws
./run.sh gui:=false
```

After about 30 seconds Gazebo spawns `robot1` and `robot2`, the dashboard (**Northline Control**) opens, and the fleet starts. It is ready when both robots are idle at home with localization OK and the **New mission** button is enabled.

| Dashboard page | Shortcut | What you can do |
|---|---|---|
| Overview | Alt+1 | Live factory, robots, routes, lidar, cameras; **Run demo jobs**, **+ New mission** (Ctrl+N), **Emergency kit delivery** |
| Mission queue | Alt+2 | Every job and its timings |
| Maps | Alt+3 | Preview and switch maps, open the **Mapping studio** |
| Obstacles | Alt+4 | Place, move or remove the pallet |
| Diagnostics | Alt+5 | Node and topic health, logs |

---

## 📦 Usage

### Your first delivery

```bash
ros2 run factory_bot send_job STORES ASSEMBLY_A
```

The nearest free robot drives to STORES, loads for 3 s, carries the part to ASSEMBLY_A (slowing to 0.15 m/s in the assembly corridor), unloads, and drives home after 10 s idle. The job is logged to `~/factory_ws/results/jobs.csv`.

### The factory

| Station | Where | Use |
|---|---|---|
| `HOME_1`, `HOME_2` | Bottom left | Charging bays; where the robots start and rest |
| `STORES` | Top left | Parts store |
| `TOOL_CRIB` | Left, middle | Tools and the **emergency kit** |
| `QC_LAB` | Top, middle | Quality control; robots enter only when it is their destination |
| `ASSEMBLY_A`, `ASSEMBLY_B` | Right | Assembly stations |

Zones: the **press cell** is forbidden, the **QC inspection bay** is authorised-entry only, and the **amber assembly corridor** limits robots to 0.15 m/s. A forklift and two workers move on fixed routes and pause when a robot comes close. Coordinates are in metres in the map frame (Gazebo world − (1, 1)).

<details>
<summary><b>More things to try</b>: job batches, emergencies, blocked aisles, traffic rules, mapping, RViz</summary>

**A batch of jobs**: four jobs, one urgent:

```bash
ros2 run factory_bot send_job --demo
```

Urgent jobs jump the queue but never interrupt a robot.

**An emergency**:

```bash
ros2 run factory_bot call_emergency ASSEMBLY_A
```

It goes to the top of the queue. If no robot is free, the closest busy robot is interrupted, fetches the kit from TOOL_CRIB and rushes it over at 0.40 m/s. A part already on board is delivered afterwards; a job not yet picked up goes back into the queue.

**Block the aisle**: start a delivery, then drop the pallet in its path (dashboard **Obstacles**, or):

```bash
ros2 topic pub --once /fleet/obstacle_event std_msgs/msg/String \
  "{data: '{\"model\": \"pallet_1\", \"place\": \"main_aisle\"}'}"
```

The robot stops, waits 3 s, rescans and replans around it. With no way round it gives up after 30 s; the job is retried and marked **FAILED** after 3 attempts. Use `"place": "parked"` to remove the pallet.

**Traffic rules**: two jobs from the same station:

```bash
ros2 run factory_bot send_job STORES ASSEMBLY_A
ros2 run factory_bot send_job STORES ASSEMBLY_B
ros2 topic echo /traffic/state
```

One robot loads while the other waits outside; a robot in the way is asked to step aside. Decisions are logged to `~/factory_ws/results/traffic.csv`. Compare with `traffic:=false`.

**Build your own map**: with both robots idle, open **Maps → Mapping studio**, pick **SLAM**, **OGM** or **SLAM + OGM**, and press **Start survey**. robot1 drives a survey route while the new map grows live. Preview the result, then **Use this map** to switch the whole fleet. The default map, `src/factory_bot/maps/factory_map.yaml`, is generated from the factory geometry.

| Mode | How the map is made |
|---|---|
| SLAM | SLAM Toolbox: scan matching and loop closure |
| OGM | Own occupancy-grid mapper on wheel odometry (drifts over time) |
| SLAM + OGM | OGM fed with SLAM's corrected poses, plus agreement scores |

**Watch in RViz**: `./run.sh gui:=false rviz:=true`

</details>

### Navigation modes

| Mode | What drives |
|---|---|
| `pure_pursuit`, `pid` | A\* (or Dijkstra, BFS) route followed by Pure Pursuit or PID |
| `double_dqn`, `ppo` | Stable-Baselines3 models (Python) |
| `double_dqn_c`, `ppo_c` | C learners |
| `double_dqn_rust`, `ppo_rust` | Rust learners (weights identical to C) |
| `*_tuned` (e.g. `ppo_c_tuned`) | The same, trained with the PSO-tuned settings |
| `pso`, `pso_c`, `pso_rust` | PSO controller: 16 particles search a speed and turn every 0.1 s; no training |
| `gap`, `hybrid_<mode>` | Gap following, alone or with a learned mode taking over when stuck or within 0.45 m of an obstacle |

Pick a mode for the whole fleet, one robot, one job or one emergency:

```bash
./run.sh gui:=false controller:=ppo_c_tuned
ros2 param set /robot1/navigator controller double_dqn_c_tuned
ros2 run factory_bot send_job STORES ASSEMBLY_A --controller ppo_rust
ros2 run factory_bot call_emergency ASSEMBLY_B --controller ppo_tuned
```

The learned modes still localize with ICP (the policy needs the goal's direction and the zone positions), but use no route, replanning or backing up. A goal fails after 30 s blocked or the time limit (240 s by default).

### Gazebo scenario runs

```bash
scripts/phase2/gazebo_scenarios.sh pure_pursuit double_dqn_c_tuned ppo_c_tuned   # S1–S3, both robots, fresh simulator each
scripts/phase2/switch_demo.sh double_dqn ppo ppo_c ppo_rust                        # switch robot1 live, one leg per mode
VIDEO=1 scripts/phase2/gazebo_scenarios.sh ppo_c_tuned                            # also record an overhead video
python3 scripts/phase2/scenario_report.py table \
  --csv ~/factory_ws/results/phase2/gazebo_scenarios/gazebo_scenarios.csv
```

Learned-mode goals give up after 150 simulated seconds in these runs (`MAPLESS_TIMEOUT`), and a run is repeated if ICP loses localization.

---

## 🧠 Train, tune and evaluate

```bash
source ~/factory_ws/env.sh

# Train one model: Python (sb3), C or Rust backend, default or tuned settings
OPENBLAS_NUM_THREADS=1 ros2 run factory_bot train_navigation --algorithm ppo --backend rust \
  --tuned results/phase2/tuning/tuning.json --output /tmp/ppo_rust_tuned.npz

# PSO tuning on the validation halls only
python3 -m factory_bot.tune_navigation --algorithm ppo
python3 -m factory_bot.tune_navigation --algorithm double_dqn

# Five-seed study on the held-out halls, C/Rust parity check, factory-map scenarios
python3 -m factory_bot.seed_study --jobs ppo:c:32 ppo:c_tuned:32 double_dqn:sb3_tuned:33 ...
python3 -m factory_bot.seed_study --parity 31 32 --summary
python3 -m factory_bot.factory_scenarios --workers 4

# Python vs C vs Rust: identical simulator, speed, held-out scores
ros2 run factory_bot benchmark_navigation
```

| Default settings | Double DQN | PPO |
|---|---|---|
| Network | 29 → 64 → 64 → 6, ReLU | actor 29 → 64 → 64 → 2, critic 29 → 64 → 64 → 1, tanh |
| Budget | 3 M transitions, 16 parallel episodes | 3 M transitions, 16 parallel episodes |
| Optimiser | Adam 3e-4, γ 0.99 | Adam 3e-4, γ 0.99 |
| Specifics | batch 64, Huber loss, replay 200 k, target copy every 1 000, ε 1 → 0.05 over 70 % | rollouts 2 048, 10 epochs, minibatch 256, GAE λ 0.95, clip 0.2, entropy 0.005 |

**Shipped models** (`src/factory_bot/config/`, seed 31): `double_dqn.zip`, `ppo.zip` and their `_tuned` versions (Python); `double_dqn_c.npz`, `ppo_c.npz`, `double_dqn_rust.npz`, `ppo_rust.npz` and their `_tuned` versions (C and Rust). All five seeds are in `results/phase2/seed_study/models/`.

<details>
<summary><b>Result files kept in the repository</b></summary>

| Folder | Contents |
|---|---|
| `results/phase2/seed_study/` | `seed_study.json`: every configuration × 5 seeds × 3 scenarios; parity checks; seed models |
| `results/phase2/tuning/`, `tuning_double_dqn/` | `tuning.json`: every PSO particle, the default and the best settings |
| `results/phase2/factory_scenarios/` | `factory_scenarios.json`: 21 factory trips per scenario, learned models and A\* baselines |
| `results/phase2/gazebo_scenarios/` | Every two-robot Gazebo attempt, and the model-switching demo |
| `results/phase2/navigation_comparison/` | Arena and backend benchmarks, hybrid controller and risk sweep, Gazebo tours, figures |
| `results/phase1/` | Planner and tracking benchmarks, Gazebo deliveries, localization and mapping checks |

New runs write under `~/factory_ws/results/`, which git ignores.

</details>

---

## ⚙️ Configuration

All options are passed to `./run.sh` as `name:=value`.

| Option | Default | Meaning |
|---|---|---|
| `gui` | `true` | Gazebo 3D window (`false` is lighter; the simulation still runs) |
| `dashboard` | `true` | Open the dashboard |
| `rviz` | `false` | Open RViz |
| `movers` | `true` | Forklift and workers move |
| `traffic` | `true` | Traffic manager on |
| `controller` | `pure_pursuit` | Any [navigation mode](#navigation-modes) |
| `algorithm` | `astar` | `astar`, `dijkstra` or `bfs` (ignored by learned modes) |
| `allocation` | `greedy` | `greedy` or `optimal` job assignment |
| `map` | `factory_map.yaml` | Absolute path of a saved map YAML |
| `cameras` | `true` | Robot RGB cameras |
| `camera_width` / `camera_height` / `camera_rate` | `512` / `288` / `8.0` | Camera resolution and frame rate |
| `robots` | `robot1,robot2` | Robots to start |

Stop with **Ctrl+C** in the `./run.sh` terminal. If anything is left over, `~/factory_ws/stop_all.sh` stops every matching Gazebo/ROS process (including other projects'). Reopen the dashboard with `ros2 run factory_bot dashboard`.

---

## 🏗️ Architecture

<p align="center"><img src="docs/assets/architecture.svg" alt="System overview" width="100%"></p>

| Node | Job |
|---|---|
| Gazebo + `ros_gz_bridge` | The simulated world; lidar, IMU, camera, clock and ground truth into ROS |
| `diff_drive_controller` | Turns speed commands into wheel speeds; publishes odometry |
| `icp_localizer` | Matches each scan to the map; publishes `map → odom` |
| `navigator` | Plans or runs the policy, drives, handles obstacles and recovery, reports status |
| `fleet_manager` | Job queue, allocation, emergencies, loading and unloading, return home |
| `traffic_manager` | Right of way, waiting at busy stations, step-aside requests |
| `obstacle_mover`, `cargo_manager` | Forklift, workers, pallet and cargo boxes |
| `map_server`, `map_coordinator` | Share the map, switch maps safely, run mapping surveys |
| `dashboard` | Operator interface (Python/Qt) |

### Project structure

```text
factory_ws/
├── run.sh  env.sh  stop_all.sh      # start, set up a terminal, clean up
├── docs/
│   ├── assets/                      # README artwork
│   ├── phase2/                      # learned navigation: method, results, modes, benchmarks
│   └── sources.md                   # third-party code sources
├── results/                         # kept result files (see above)
├── scripts/                         # factory asset generation; Gazebo scenario runs and videos
├── bags/                            # mapping recording used to build the factory map
└── src/
    ├── factory_bot/                 # the ROS 2 package
    │   ├── factory_bot/             # nodes, planners, controllers, RL environment and learners
    │   ├── launch/  config/  urdf/  worlds/  maps/  rviz/  models/
    │   └── test/                    # unit tests
    ├── factory_navigation_c/        # simulator, networks, PSO and learners in C
    ├── factory_navigation_rust/     # the same in Rust
    └── factory_mapping_c/           # occupancy grid and SLAM in C
```

---

## ✅ Testing and benchmarks

```bash
source ~/factory_ws/env.sh
cd ~/factory_ws/src/factory_bot
python3 -m pytest test/ -q                                   # all unit tests (no Gazebo needed)

ros2 run factory_bot plan_benchmark      # BFS vs Dijkstra vs A*
ros2 run factory_bot track_benchmark     # PID and Pure Pursuit vs the learned modes on every station pair
ros2 run factory_bot show_grid           # picture of the planning grid
ros2 run factory_bot loc_check --ros-args -p use_sim_time:=true   # localization error, in a running sim
```

<details>
<summary>Single-robot and traffic tests (need the simulation without the fleet manager)</summary>

```bash
ros2 launch factory_bot fleet_sim.launch.py movers:=false          # terminal 1
ros2 launch factory_bot navigation.launch.py                       # terminal 2
ros2 run factory_bot nav_test --ros-args -p use_sim_time:=true -p controller:=pid    # terminal 3
ros2 run factory_bot traffic_manager --ros-args -p use_sim_time:=true
ros2 run factory_bot traffic_test --ros-args -p use_sim_time:=true -p 'rules:="on"'
```

</details>

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `Build first: ... colcon build` when sourcing `env.sh` | Run `colcon build --symlink-install` |
| `nobody is listening on /delivery_request` | The fleet starts 15 s after the simulation; wait |
| Dashboard buttons are greyed out | Wait until both robots show localization OK |
| Robots don't move, or "localization lost" | Give ICP a few seconds; otherwise Ctrl+C, `./stop_all.sh`, start again (two simulations at once is the usual cause) |
| Very slow simulation, ICP drops out | Use `gui:=false cameras:=false movers:=false`, close RViz, and don't train in parallel |
| Display or lidar errors over SSH | Start `./run.sh` from a terminal inside the Ubuntu desktop |
| White or missing materials in Gazebo | Start with `./run.sh`, which sets the Ogre renderer and software rendering |
| A map can't be activated | Robots must be idle at a spot the new map covers |

---

## 📄 License

Code is released under the MIT licence (see `src/factory_bot/package.xml`). 3D models are Sketchfab assets under CC BY 4.0, listed with their creators in [`SKETCHFAB_CREDITS.md`](src/factory_bot/models/industrial_factory/SKETCHFAB_CREDITS.md); textures are from ambientCG (CC0). Adapted third-party code is listed in [`docs/sources.md`](docs/sources.md).
