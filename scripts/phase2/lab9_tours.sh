#!/usr/bin/env bash
# Gazebo tours of the gap-following and hybrid modes: a fresh simulator per mode (movers off), then robot1's nav_test tour with that
# mode; rows are appended to results/gazebo_nav.csv (a copy of it is kept first in
# /tmp/gazebo_nav.before_lab9.csv). Prints the hand-overs and the navigator's ARRIVED / FAILED lines.
#   scripts/phase2/lab9_tours.sh gap hybrid_ppo_c hybrid_double_dqn_c
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$here/../.." || exit 1
[[ -f results/gazebo_nav.csv ]] && cp results/gazebo_nav.csv /tmp/gazebo_nav.before_lab9.csv
for mode in "$@"; do
  "$here/stop_sim.sh"
  "$here/start_sim.sh"
  for i in $(seq 1 30); do
    grep -qE "ICP accepted (1[5-9]|2[0-9])/" /tmp/gz_nav.log 2>/dev/null && { echo "localization ok $(date +%T)"; break; }
    sleep 5
  done
  sleep 10
  "$here/run_tours.sh" "$mode"
  echo "localization-lost warnings: $(grep -c 'localization lost' /tmp/gz_nav.log)"
  echo "hand-overs: $(grep -c 'takes over for 3 s' /tmp/gz_nav.log)"
  grep -E "(ARRIVED|FAILED) " /tmp/gz_nav.log | sed -E 's/.*robot1: //'
  cp /tmp/gz_nav.log /tmp/gz_nav_$mode.log
done
"$here/stop_sim.sh"
echo ALLDONE
