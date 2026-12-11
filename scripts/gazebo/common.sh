# Helpers shared by gazebo_scenarios.sh and switch_demo.sh (sourced, not run). Needs env.sh sourced.

# wait_localized SECONDS ROBOT... : true once every robot's ICP has accepted 15+ scans in one report
# (/tmp/gz_nav.log) and its navigator is ready; false after SECONDS.
wait_localized() {
  local limit=$1 r ok; shift
  for _ in $(seq 1 $((limit / 5))); do
    ok=1
    for r in "$@"; do
      grep -qE "$r: ICP accepted (1[5-9]|[2-9][0-9])/" /tmp/gz_nav.log 2>/dev/null || ok=0
      grep -q "$r: navigator ready" /tmp/gz_nav.log 2>/dev/null || ok=0
    done
    (( ok )) && return 0
    sleep 5
  done
  return 1
}

# check_mode MODE : true if this build's navigator can drive MODE (classical controller, or a
# planner-free mode in navigation_policies.POLICIES whose model loads); prints why not otherwise.
check_mode() {
  python3 - "$1" <<'EOF'
import sys
mode = sys.argv[1]
if mode in ("pure_pursuit", "pid"):
    sys.exit(0)
from factory_bot.navigation_policies import POLICIES
if mode not in POLICIES:
    print(f"mode {mode} is not in this build's navigation_policies.POLICIES")
    sys.exit(2)
try:
    POLICIES[mode]()                     # loads the model file from the installed config/
except Exception as e:                   # noqa: BLE001 - report any load failure as a skip reason
    print(f"mode {mode}: model does not load: {type(e).__name__}: {e}")
    sys.exit(3)
EOF
}

# set_param NODE NAME VALUE : ros2 param set, retried (a freshly started ros2 daemon may not know the
# node yet: "Node not found"); prints the last answer, true if it was successful.
# ros2 param looks the node up in the node list, which on the loaded VM can stay empty while the node's
# services still answer, so after that it calls the node's set_parameters service directly (a number
# with a decimal point is sent as a double, anything else as a string).
set_param() {
  local out ok=0 type field val
  for _ in 1 2 3; do
    out=$(timeout 60 ros2 param set "$1" "$2" "$3" 2>&1 | tail -1)
    [[ $out == *successful* ]] && { ok=1; break; }
    sleep 5
  done
  if (( ! ok )); then
    if [[ $3 =~ ^-?[0-9]+\.[0-9]*$ ]]; then type=3 field=double_value val=$3
    else type=4 field=string_value val="'$3'"; fi
    out=$(timeout 120 ros2 service call "$1/set_parameters" rcl_interfaces/srv/SetParameters \
      "{parameters: [{name: $2, value: {type: $type, $field: $val}}]}" 2>&1 | tr -d '\n')
    if [[ $out == *"successful=True"* ]]; then ok=1 out="Set parameter successful (set_parameters service)"
    else out="set_parameters service failed: ${out: -160}"; fi
  fi
  echo "$out"
  (( ok ))
}

# video_start FILE / video_stop FILE : record the overhead camera (start_sim.sh with VIDEO=1) to FILE.mp4;
# frames are stamped with simulation time. Do nothing unless VIDEO=1.
video_call() {
  timeout 60 gz service -s /overhead_camera/record_video --reqtype gz.msgs.VideoRecord \
    --reptype gz.msgs.Boolean --timeout 30000 --req "$1" 2>&1 | tr -d '\n'
}
video_start() {
  [[ ${VIDEO:-0} == 1 ]] || return 0
  mkdir -p "$(dirname "$1")"; rm -f "$1"
  echo "  video start $(basename "$1"): $(video_call "start: true, format: \"mp4\", save_filename: \"$1\"")"
}
video_stop() {
  [[ ${VIDEO:-0} == 1 ]] || return 0
  echo "  video stop: $(video_call "stop: true, save_filename: \"$1\"")"
  for _ in $(seq 1 30); do [[ -s $1 ]] && break; sleep 2; done   # the recorder writes the file on stop
  [[ -s $1 ]] && echo "  video saved $(du -h "$1" | cut -f1) $1" || echo "  video missing: $1"
}

# icp_stuck : true while a robot's ICP has failed 300+ times in a row (about a minute: LOST; on this VM
# it does not come back, so the run is stopped early and repeated)
icp_stuck() {
  tail -n 60 /tmp/gz_nav.log 2>/dev/null | grep -oE "ICP failed [0-9]+ times" \
    | awk '$3 >= 300 { stuck = 1 } END { exit !stuck }'
}

# loc_broken ROBOT... : true (and says why) if localization broke during a run: ICP stuck LOST (above), or
# a robot's ICP silent for 60 s - its lidar scans stopped reaching ROS (seen on this VM: Gazebo still
# publishes the scan, the bridge stops delivering it), so its pose goes stale and its navigator stops
loc_broken() {
  if icp_stuck; then echo "ICP localization LOST and not recovering"; return 0; fi
  local r last now
  now=$(date +%s)
  for r in "$@"; do
    last=$(grep "\[$r.icp_localizer\]" /tmp/gz_nav.log 2>/dev/null | tail -1 | grep -oE '\[[0-9]{10}\.' | tr -dc 0-9)
    if [[ -n $last ]] && (( now - last > 60 )); then
      echo "$r: no ICP report for $((now - last)) s (its lidar scans stopped arriving)"; return 0
    fi
  done
  return 1
}

# icp_lost_since LINE : ICP LOST events in /tmp/gz_nav.log after line LINE
icp_lost_since() {
  tail -n +$(($1 + 1)) /tmp/gz_nav.log 2>/dev/null | grep -c "LOST (ICP failed"
}

# Tracked result files the Gazebo tools write by default; scenario runs must leave them unchanged.
TRACKED_RESULTS="results/gazebo_nav.csv results/jobs.csv results/traffic.csv"

# guard_tracked_results backup|check DIR : copy them to DIR first; afterwards restore any that changed
guard_tracked_results() {
  local what=$1 dir=$2 f
  mkdir -p "$dir"
  for f in $TRACKED_RESULTS; do
    [[ -f $f ]] || continue
    if [[ $what == backup ]]; then
      cp -p "$f" "$dir/$(basename "$f")"
    elif ! cmp -s "$f" "$dir/$(basename "$f")"; then
      echo "WARNING: $f changed during the run - restored from $dir"
      cp -p "$dir/$(basename "$f")" "$f"
    fi
  done
  if [[ $what == check ]]; then
    git status --short -- $TRACKED_RESULTS
  fi
}
