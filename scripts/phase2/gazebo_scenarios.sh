#!/usr/bin/env bash
# Two-robot Gazebo scenarios, each on a fresh simulator, for every navigation mode given:
#   S1 static     movers off: robot1 and robot2 run nav_test station tours at the same time; the tours
#                 cross (default robot1 ASSEMBLY_B ASSEMBLY_A QC_LAB: it sets off east past HOME_2 just as
#                 robot2 leaves it north for TOOL_CRIB STORES HOME_2)
#   S2 dynamic    movers on (forklift and workers): the same two tours
#   S3 emergency  movers on: the fleet manager runs two routine jobs (send_job --controller MODE); some
#                 seconds after a robot sets off with its cargo, call_emergency --controller MODE makes the
#                 scheduler interrupt a robot (s3_emergency.py sends them and records what happens)
# The navigators' default controller is MODE too (traffic ASIDE moves, fleet RETURNING legs), and the
# traffic manager runs in every scenario. If ICP reports LOST during a run, or a robot's ICP goes silent
# (its lidar scans stop reaching ROS), the scenario is stopped early and run once more.
# Planner-free goals give up after MAPLESS_TIMEOUT simulated seconds (navigator parameter mapless_timeout,
# set on the running navigators; 150 s here instead of the navigator's 240 s default, because the VM runs
# at about 0.4x real time); nav_test's goal_timeout is 30 s longer.
# Results: $OUT/gazebo_scenarios.csv (one row per goal or job; seconds are simulated), logs in
# $OUT/logs/MODE_S#.* (MODE_S#_try2.* for a rerun). results/gazebo_nav.csv, jobs.csv and traffic.csv are
# never written (backed up first and checked afterwards).
#   scripts/phase2/gazebo_scenarios.sh pure_pursuit double_dqn_c ppo_c
# Environment (defaults): SCENARIOS="S1 S2 S3"  OUT=~/factory_ws/results/phase2/gazebo_scenarios
#   R1_TOUR=ASSEMBLY_B,ASSEMBLY_A,QC_LAB  R2_TOUR=TOOL_CRIB,STORES,HOME_2  MAPLESS_TIMEOUT=150
#   S3_JOBS="TOOL_CRIB:QC_LAB ASSEMBLY_B:ASSEMBLY_A"  S3_EMERGENCY=STORES  S3_DELAY=20 (sim s)
#   S3_SIM_CAP=480 (sim s from the jobs to the end of following)
#   WALL_CAP=1800 (wall s per scenario run)  RERUN_ON_ICP_LOST=1
#   VIDEO=0 (1: record each run from an overhead camera to $OUT/videos/MODE_S#[_try2].mp4, in simulated time)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
cd "$repo" || exit 1
source ./env.sh || exit 1
source "$here/common.sh"

OUT="${OUT:-$HOME/factory_ws/results/phase2/gazebo_scenarios}"
LOGS="$OUT/logs"
CSV="$OUT/gazebo_scenarios.csv"
SCENARIOS="${SCENARIOS:-S1 S2 S3}"
R1_TOUR="${R1_TOUR:-ASSEMBLY_B,ASSEMBLY_A,QC_LAB}"
R2_TOUR="${R2_TOUR:-TOOL_CRIB,STORES,HOME_2}"
MAPLESS_TIMEOUT=$(printf '%.1f' "${MAPLESS_TIMEOUT:-150}")
GOAL_TIMEOUT=$(awk -v m="$MAPLESS_TIMEOUT" 'BEGIN { printf "%.1f", m + 30 }')
S3_JOBS="${S3_JOBS:-TOOL_CRIB:QC_LAB ASSEMBLY_B:ASSEMBLY_A}"
S3_SIM_CAP="${S3_SIM_CAP:-480}"
S3_EMERGENCY="${S3_EMERGENCY:-STORES}"
S3_DELAY="${S3_DELAY:-20}"
WALL_CAP="${WALL_CAP:-1800}"
mkdir -p "$LOGS"
(( $# )) || { echo "usage: $0 MODE..." >&2; exit 2; }
guard_tracked_results backup "$OUT/.tracked_results_backup"
ros2 daemon status 2>&1 | grep -q "is running" && daemon_was_running=1 || daemon_was_running=0

# run_tours TAG MODE : robot1 and robot2 nav_test tours at the same time; waits for both reports
run_tours() {
  local tag=$1 mode=$2 r tour pids=() waited=0 timeout=270.0 why
  # nav_test's goal_timeout: 30 s past the planner-free limit; classical goals keep nav_test's default
  [[ $mode == pure_pursuit || $mode == pid ]] || timeout=$GOAL_TIMEOUT
  for r in robot1 robot2; do
    [[ $r == robot1 ]] && tour=$R1_TOUR || tour=$R2_TOUR
    rm -f "$LOGS/$tag.nav_test_$r.csv"
    setsid ros2 run factory_bot nav_test --ros-args -r __node:=nav_test_$r -p use_sim_time:=true \
      -p robot:=$r -p controller:="$mode" -p "tour:=[$tour]" -p csv:="$LOGS/$tag.nav_test_$r.csv" \
      -p goal_timeout:="$timeout" \
      > "$LOGS/$tag.nav_test_$r.log" 2>&1 < /dev/null &
    pids+=($!)
  done
  while (( waited < WALL_CAP )); do
    local finished=0
    for i in 0 1; do
      r=robot$((i + 1))
      if grep -q "appended" "$LOGS/$tag.nav_test_$r.log" || ! kill -0 "${pids[$i]}" 2>/dev/null; then
        finished=$((finished + 1))
      fi
    done
    (( finished == 2 )) && break
    if why=$(loc_broken robot1 robot2); then LOC_BROKEN=$why; echo "  $why - stopping the tours"; break; fi
    sleep 5; waited=$((waited + 5))
  done
  (( waited >= WALL_CAP )) && echo "  wall-clock cap ($WALL_CAP s) reached - stopping the tours"
  for pid in "${pids[@]}"; do kill -INT -"$pid" 2>/dev/null; done
  sleep 3
  for pid in "${pids[@]}"; do kill -9 -"$pid" 2>/dev/null; done
}

# run_emergency TAG MODE : fleet manager (+ the traffic manager already running), jobs and the emergency
run_emergency() {
  local tag=$1 mode=$2
  rm -f "$LOGS/$tag.jobs.csv"
  setsid nohup ros2 run factory_bot fleet_manager --ros-args -p use_sim_time:=true -p controller:="$mode" \
    -p results_csv:="$LOGS/$tag.jobs.csv" > /tmp/gz_fleet.log 2>&1 < /dev/null &
  python3 "$here/s3_emergency.py" --mode "$mode" --jobs $S3_JOBS \
    --emergency "$S3_EMERGENCY" --delay "$S3_DELAY" --sim-cap "$S3_SIM_CAP" --out "$LOGS/$tag.s3.json" \
    > "$LOGS/$tag.s3_emergency.log" 2>&1 < /dev/null &
  local pid=$! waited=0 why
  while kill -0 $pid 2>/dev/null; do
    if (( waited >= WALL_CAP )); then echo "  wall-clock cap ($WALL_CAP s) reached"; kill -INT $pid; break; fi
    if why=$(loc_broken robot1 robot2); then LOC_BROKEN=$why; echo "  $why - stopping S3"; kill -INT $pid; break; fi
    sleep 5; waited=$((waited + 5))
  done
  wait $pid
  tail -25 "$LOGS/$tag.s3_emergency.log"
}

# run_scenario MODE S# ATTEMPT : returns 3 if localization failed or ICP got lost (worth one rerun)
run_scenario() {
  local mode=$1 sc=$2 attempt=$3 movers=true tag="$1_$2" start_line rc=0 t0 lost
  [[ $sc == S1 ]] && movers=false
  (( attempt > 1 )) && tag="${tag}_try$attempt"
  LOC_BROKEN=""
  echo "=== $mode $sc (movers $movers, attempt $attempt) $(date +%T)"
  rm -f "$LOGS/$tag".*
  "$here/stop_sim.sh"
  rm -f /tmp/gz_traffic.log /tmp/gz_fleet.log /tmp/gz_watch.log
  MOVERS=$movers NAV_CONTROLLER=$mode "$here/start_sim.sh"
  if ! wait_localized 300 robot1 robot2; then
    echo "  robots not localized after 300 s"
    cp /tmp/gz_nav.log "$LOGS/$tag.gz_nav.log"; cp /tmp/gz_sim.log "$LOGS/$tag.gz_sim.log"
    python3 "$here/scenario_report.py" failed --csv "$CSV" --mode "$mode" --scenario "$sc" \
      --attempt "$attempt" --reason "robots not localized after 300 s"
    return 3
  fi
  echo "  localization ok $(date +%T)"
  for r in robot1 robot2; do
    echo "  $r mapless_timeout: $(set_param /$r/navigator mapless_timeout "$MAPLESS_TIMEOUT")"
  done
  sleep 5
  start_line=$(wc -l < /tmp/gz_nav.log)
  setsid nohup ros2 run factory_bot traffic_manager --ros-args -p use_sim_time:=true \
    -p results_csv:="$LOGS/$tag.traffic.csv" > /tmp/gz_traffic.log 2>&1 < /dev/null &
  setsid nohup python3 "$here/scenario_watch.py" --out "$LOGS/$tag.watch.json" \
    > /tmp/gz_watch.log 2>&1 < /dev/null &
  local watch=$!
  sleep 5
  video_start "$OUT/videos/$tag.mp4"
  t0=$(date +%s)
  if [[ $sc == S3 ]]; then run_emergency "$tag" "$mode"; else run_tours "$tag" "$mode"; fi
  local wall=$(( $(date +%s) - t0 ))
  video_stop "$OUT/videos/$tag.mp4"
  kill -INT -"$watch" 2>/dev/null; sleep 3
  lost=$(icp_lost_since "$start_line")
  for f in gz_nav gz_sim gz_traffic gz_fleet gz_watch; do
    [[ -f /tmp/$f.log ]] && cp "/tmp/$f.log" "$LOGS/$tag.$f.log"
  done
  if [[ $sc == S3 ]]; then
    python3 "$here/scenario_report.py" emergency --csv "$CSV" --mode "$mode" --scenario "$sc" \
      --attempt "$attempt" --icp-lost "$lost" --wall "$wall" --watch "$LOGS/$tag.watch.json" \
      --s3 "$LOGS/$tag.s3.json" --jobs "$LOGS/$tag.jobs.csv" --note "$LOC_BROKEN"
  else
    python3 "$here/scenario_report.py" tours --csv "$CSV" --mode "$mode" --scenario "$sc" \
      --attempt "$attempt" --icp-lost "$lost" --wall "$wall" --watch "$LOGS/$tag.watch.json" \
      --note "$LOC_BROKEN" --robot robot1 "$R1_TOUR" "$LOGS/$tag.nav_test_robot1.csv" "$LOGS/$tag.nav_test_robot1.log" \
      --robot robot2 "$R2_TOUR" "$LOGS/$tag.nav_test_robot2.csv" "$LOGS/$tag.nav_test_robot2.log"
  fi
  echo "  ICP LOST events: $lost, wall clock ${wall} s${LOC_BROKEN:+, localization broke: $LOC_BROKEN}"
  (( lost > 0 )) && rc=3
  [[ -n $LOC_BROKEN ]] && rc=3
  return $rc
}

for mode in "$@"; do
  if ! why=$(check_mode "$mode"); then
    echo "=== $mode skipped: $why"
    for sc in $SCENARIOS; do
      python3 "$here/scenario_report.py" failed --csv "$CSV" --mode "$mode" --scenario "$sc" --attempt 1 \
        --reason "skipped: $why"
    done
    continue
  fi
  for sc in $SCENARIOS; do
    run_scenario "$mode" "$sc" 1
    if [[ $? -eq 3 && ${RERUN_ON_ICP_LOST:-1} == 1 ]]; then
      echo "  localization lost, broken or not ready - running $mode $sc once more"
      run_scenario "$mode" "$sc" 2
    fi
  done
done
"$here/stop_sim.sh"
(( daemon_was_running )) || ros2 daemon stop > /dev/null 2>&1
guard_tracked_results check "$OUT/.tracked_results_backup"
python3 "$here/scenario_report.py" table --csv "$CSV"
echo ALLDONE
