#!/usr/bin/env bash
# Model-switching demo: one fresh simulator (movers off); robot1 drives one leg per mode, back and forth
# between TOOL_CRIB and STORES, and before each leg the RUNNING navigator is switched to that mode:
#   ros2 param set /robot1/navigator controller MODE
# nav_test then sends goals without a controller (send_controller:=false), so the navigator's own
# parameter decides, and the row records the mode the navigator reported for the goal. Any mode this
# build knows works: pure_pursuit, pid, and every planner-free mode in navigation_policies.POLICIES
# (double_dqn / ppo / pso, _c / _rust, _tuned ones once their models are in config/ and built).
# A mode that is unknown or whose model does not load is skipped (checked before the simulator starts).
# Planner-free goals give up after MAPLESS_TIMEOUT simulated seconds (default 150; the navigator's own
# default is 240), set on the running navigator like the controller.
#   scripts/phase2/switch_demo.sh double_dqn double_dqn_c double_dqn_rust ppo ppo_c ppo_rust
# Results: $OUT/switch_demo.csv (one row per leg), logs in $OUT/logs/switch_*.
# Environment (defaults): OUT=~/factory_ws/results/phase2/gazebo_scenarios  STATIONS="STORES TOOL_CRIB"
#   START=TOOL_CRIB (driven to first with pure_pursuit)  LEG_CAP=900 (wall s per leg)  MAPLESS_TIMEOUT=150
#   VIDEO=0 (1: record from an overhead camera to $OUT/videos/switch_demo[_rN].mp4, one per simulator)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
cd "$repo" || exit 1
source ./env.sh || exit 1
source "$here/common.sh"

OUT="${OUT:-$HOME/factory_ws/results/phase2/gazebo_scenarios}"
LOGS="$OUT/logs"
CSV="$OUT/switch_demo.csv"
read -r -a STATIONS <<< "${STATIONS:-STORES TOOL_CRIB}"
START="${START:-TOOL_CRIB}"
LEG_CAP="${LEG_CAP:-900}"
MAPLESS_TIMEOUT=$(printf '%.1f' "${MAPLESS_TIMEOUT:-150}")
GOAL_TIMEOUT=$(awk -v m="$MAPLESS_TIMEOUT" 'BEGIN { printf "%.1f", m + 30 }')
mkdir -p "$LOGS"
(( $# )) || { echo "usage: $0 MODE..." >&2; exit 2; }
guard_tracked_results backup "$OUT/.tracked_results_backup_switch"
RUN_ID=$(date +%Y-%m-%dT%H:%M:%S)
ros2 daemon status 2>&1 | grep -q "is running" && daemon_was_running=1 || daemon_was_running=0

declare -A skip
for mode in "$@"; do
  if ! why=$(check_mode "$mode"); then skip[$mode]="skipped: $why"; echo "$mode: ${skip[$mode]}"; fi
done

# leg N MODE STATION : switch robot1's navigator to MODE and drive it to STATION.
# Returns 1 if the parameter could not be set, 2 if ICP localization got lost and did not come back.
leg() {
  local n=$1 mode=$2 station=$3 log="$LOGS/switch_leg$1.nav_test.log" csv="$LOGS/switch_leg$1.nav_test.csv"
  rm -f "$log" "$csv"
  if ! set_param /robot1/navigator controller "$mode" > "$LOGS/switch_leg$n.param.log"; then
    echo "  could not set the parameter: $(cat "$LOGS/switch_leg$n.param.log")"
    return 1
  fi
  echo "  $(timeout 120 ros2 param get /robot1/navigator controller 2>&1 | tail -1)"
  local timeout=$GOAL_TIMEOUT                 # nav_test's goal_timeout; classical goals keep its default
  [[ $mode == pure_pursuit || $mode == pid ]] && timeout=270.0
  setsid ros2 run factory_bot nav_test --ros-args -r __node:=nav_test_switch -p use_sim_time:=true \
    -p robot:=robot1 -p send_controller:=false -p "tour:=[$station]" -p csv:="$csv" -p goal_timeout:="$timeout" \
    > "$log" 2>&1 < /dev/null &
  local pid=$! waited=0 rc=0 why
  while (( waited < LEG_CAP )); do
    grep -q "appended" "$log" && break
    kill -0 $pid 2>/dev/null || break
    if why=$(loc_broken robot1); then echo "  $why"; rc=2; break; fi
    sleep 3; waited=$((waited + 3))
  done
  kill -INT -$pid 2>/dev/null; sleep 2; kill -9 -$pid 2>/dev/null
  return $rc
}

# row N MODE FROM TO [scenario_report switch options...]
row() {
  local n=$1 mode=$2 from=$3 to=$4; shift 4
  python3 "$here/scenario_report.py" switch --out "$CSV" --run "$RUN_ID" --leg "$n" --mode "$mode" --from "$from" \
    --to "$to" "$@"
}

# fresh_sim TAG : a fresh simulator, robot1 localized, mapless_timeout set, robot1 driven to START (leg 0TAG)
fresh_sim() {
  "$here/stop_sim.sh"
  MOVERS=false NAV_CONTROLLER=pure_pursuit "$here/start_sim.sh"
  if ! wait_localized 300 robot1 robot2; then echo "robots not localized after 300 s"; return 1; fi
  echo "localization ok $(date +%T)"
  video_file="$OUT/videos/switch_demo${1:+_$1}.mp4"
  video_start "$video_file"
  echo "mapless_timeout: $(set_param /robot1/navigator mapless_timeout "$MAPLESS_TIMEOUT")"
  sleep 5
  echo "--- leg 0$1: pure_pursuit to $START (start position)"
  leg "0$1" pure_pursuit "$START"
  row "0$1" pure_pursuit HOME_1 "$START" --nav "$LOGS/switch_leg0$1.nav_test.csv"
  here_now=$START
}

save_logs() {
  cp /tmp/gz_nav.log "$LOGS/switch_demo$1.gz_nav.log"; cp /tmp/gz_sim.log "$LOGS/switch_demo$1.gz_sim.log"
}

echo "=== switch demo $(date +%T): $*"
restarts=0
if ! fresh_sim ""; then save_logs ""; "$here/stop_sim.sh"; exit 1; fi
i=0
for mode in "$@"; do
  i=$((i + 1))
  next_station() {
    station=${STATIONS[$(( (i - 1) % ${#STATIONS[@]} ))]}
    [[ $station == "$here_now" ]] && station=${STATIONS[$(( i % ${#STATIONS[@]} ))]}
  }
  next_station
  echo "--- leg $i: $mode, $here_now -> $station $(date +%T)"
  if [[ -n ${skip[$mode]:-} ]]; then
    row "$i" "$mode" "$here_now" "$station" --skip "${skip[$mode]}"
    continue
  fi
  leg "$i" "$mode" "$station"; rc=$?
  if (( rc == 2 && restarts < 2 )); then
    restarts=$((restarts + 1))
    row "$i" "$mode" "$here_now" "$station" --nav "$LOGS/switch_leg$i.nav_test.csv" --result ICP_LOST \
      --skip "localization lost or its scans stopped (VM issue): simulator restarted, leg repeated"
    save_logs ".lost$restarts"
    video_stop "$video_file"
    echo "  restarting the simulator and repeating leg $i (restart $restarts)"
    fresh_sim "r$restarts" || break
    next_station
    echo "--- leg $i again: $mode, $here_now -> $station $(date +%T)"
    leg "$i" "$mode" "$station"; rc=$?
  fi
  case $rc in
    0) row "$i" "$mode" "$here_now" "$station" --nav "$LOGS/switch_leg$i.nav_test.csv" ;;
    1) row "$i" "$mode" "$here_now" "$station" --skip "parameter could not be set" ;;
    *) row "$i" "$mode" "$here_now" "$station" --nav "$LOGS/switch_leg$i.nav_test.csv" --result ICP_LOST \
         --skip "localization lost or its scans stopped (VM issue)" ;;
  esac
  here_now=$station
done
echo "ICP LOST events in the last simulator: $(icp_lost_since 0); simulator restarts: $restarts"
video_stop "$video_file"
save_logs ""
"$here/stop_sim.sh"
(( daemon_was_running )) || ros2 daemon stop > /dev/null 2>&1
guard_tracked_results check "$OUT/.tracked_results_backup_switch"
python3 "$here/scenario_report.py" table --switch "$CSV"
echo ALLDONE
