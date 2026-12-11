#!/usr/bin/env bash
# Stop the Gazebo factory stack that start_sim.sh and the scenario scripts start, and nothing else:
# the factory_bot launches, Gazebo and its bridge, the map server, and the factory_bot nodes these
# scripts run (other factory_bot programs, e.g. a training or benchmark run, are left alone).
# The patterns are bracketed so pkill does not match its own command line.
nodes='navigator|icp_localizer|nav_test|fleet_manager|traffic_manager|obstacle_mover|cargo_manager|send_job|call_emergency'
for sig in TERM KILL; do
  pkill -$sig -f "[r]os2 launch factory_bot"
  pkill -$sig -f "[r]os2 run factory_bot ($nodes)( |$)"
  pkill -$sig -f "[i]nstall/factory_bot/lib/factory_bot/($nodes)( |$)"
  pkill -$sig -f "[g]z sim"
  pkill -$sig -f "[n]av2_map_server"; pkill -$sig -f "[n]av2_lifecycle_manager"
  pkill -$sig -f "[r]os_gz_bridge"; pkill -$sig -f "[r]obot_state_publisher"
  pkill -$sig -f "[r]os_gz_sim/create"; pkill -$sig -f "[c]ontroller_manager/spawner"
  pkill -$sig -f "scripts/gazebo/([s]cenario_watch|[s]3_emergency)\.py"
  sleep 8
done
