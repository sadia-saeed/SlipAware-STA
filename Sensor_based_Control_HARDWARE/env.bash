# Source this file in every hardware terminal.
# Clear overlays from the other laptop and unrelated controller installations.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH ROS_PACKAGE_PATH
source /opt/ros/humble/setup.bash
_sta_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Optional local dependency overlay; fresh clones can use rosdep/system packages.
if [[ -f "$_sta_workspace/../.sta_hardware_deps/env.bash" ]]; then
    source "$_sta_workspace/../.sta_hardware_deps/env.bash"
fi
if [[ -f "$_sta_workspace/install/local_setup.bash" ]]; then
    source "$_sta_workspace/install/local_setup.bash"
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
export ROS_LOCALHOST_ONLY=0
export TURTLEBOT3_MODEL=burger
export ROS_LOG_DIR="$_sta_workspace/log/ros"
unset _sta_workspace
