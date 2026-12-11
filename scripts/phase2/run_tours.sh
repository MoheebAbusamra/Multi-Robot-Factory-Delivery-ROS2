#!/usr/bin/env bash
# Run nav_test's station tour (robot1, its default tour) once per navigation mode, on a simulator and
# navigation that are already running (start_sim.sh). nav_test keeps spinning after its report, so it is
# stopped once it has appended its rows. They go to results/gazebo_nav.csv, or to NAV_CSV if set.
#   scripts/phase2/run_tours.sh pure_pursuit ppo_c
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$repo" || exit 1
source ./env.sh || exit 1
extra=()
if [[ -n "${NAV_CSV:-}" ]]; then extra=(-p "csv:=$NAV_CSV"); fi
for mode in "$@"; do
  log=/tmp/nav_test_$mode.log
  echo "=== $mode $(date +%T)"
  setsid ros2 run factory_bot nav_test --ros-args -p use_sim_time:=true -p controller:="$mode" "${extra[@]}" \
    > "$log" 2>&1 < /dev/null &
  pid=$!
  for _ in $(seq 1 1500); do                    # up to 25 min wall clock per tour
    grep -q "appended" "$log" && break
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  kill -INT -$pid 2>/dev/null; sleep 2; kill -9 -$pid 2>/dev/null
  sed -n '/^goal /,/^appended/p' "$log"
  grep -q "appended" "$log" || { echo "no report - last lines:"; tail -5 "$log"; }
done
