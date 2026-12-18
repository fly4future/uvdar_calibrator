#!/bin/bash
# Entry point of the Docker images: source ROS and start the web app.
# Arguments go to the web app (see --help), e.g. config/start.sh --device 12345678
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"

source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
[ -f /deps_ws/install/setup.bash ] && source /deps_ws/install/setup.bash
[ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_zenoh_cpp}"

# Run from the source tree, so the app finds config/ next to it
cd "$SCRIPT_DIR/.." || exit 1
exec python3 -m uvdar_calibrator.apps.web_app "$@"
