#!/usr/bin/env bash
# Start the Gazebo factory (no window, no cameras) and navigation (ICP localization + one navigator per
# robot), as in README section 13 "Single-robot and traffic tests". Environment set up like run.sh.
#   MOVERS=true|false     forklift and workers moving (default false)
#   VIDEO=1               add an overhead camera that can record videos (scripts/phase2/overhead_camera.sdf)
#   NAV_CONTROLLER=MODE   the navigators' default controller (default pure_pursuit); goals that name no
#                         controller (traffic ASIDE moves, fleet RETURNING legs) use it
# Extra name:=value arguments go to fleet_sim.launch.py. Logs: /tmp/gz_sim.log and /tmp/gz_nav.log.
#   scripts/phase2/start_sim.sh
#   MOVERS=true NAV_CONTROLLER=ppo_c scripts/phase2/start_sim.sh
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$repo" || exit 1
source ./env.sh || exit 1
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
if [[ -z "${DISPLAY:-}" ]]; then
  auth=$(find "/run/user/$(id -u)" -maxdepth 1 -name '.mutter-Xwaylandauth.*' -print -quit 2>/dev/null)
  if [[ -n "$auth" ]]; then export DISPLAY=:0 XAUTHORITY="$auth"; fi
fi
movers="${MOVERS:-false}" controller="${NAV_CONTROLLER:-pure_pursuit}"
setsid nohup ros2 launch factory_bot fleet_sim.launch.py movers:="$movers" gui:=false cameras:=false "$@" \
  > /tmp/gz_sim.log 2>&1 < /dev/null &
sleep 30
if [[ "${VIDEO:-0}" == 1 ]]; then   # overhead camera with a video recorder (common.sh video_start/stop)
  # create replaces the file's <pose> with its own -x/-y/-z/-R/-P/-Y (default 0), so give the pose here
  timeout 60 ros2 run ros_gz_sim create -world factory -name overhead_camera \
    -file "$repo/scripts/phase2/overhead_camera.sdf" -x 8.05 -y 7.15 -z 21.5 -P 1.5707963 -Y 1.5707963 \
    > /tmp/gz_camera.log 2>&1 \
    || echo "could not spawn the overhead camera (/tmp/gz_camera.log)"
fi
setsid nohup ros2 launch factory_bot navigation.launch.py controller:="$controller" \
  > /tmp/gz_nav.log 2>&1 < /dev/null &
echo "started sim (movers $movers) and navigation (controller $controller)"
