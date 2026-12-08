# Source in each Bash terminal. Use only the system Humble underlay and this workspace.
# Existing unrelated ROS overlays on this PC contain other sta_controller versions.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH ROS_PACKAGE_PATH
source /opt/ros/humble/setup.bash
_sta_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$_sta_workspace/install/local_setup.bash" ]]; then
    source "$_sta_workspace/install/local_setup.bash"
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
export ROS_LOCALHOST_ONLY=0
# Gazebo, localization, controller, dashboard, RViz and the ROS daemon exceed
# Cyclone DDS's default 10 automatic participant slots in one domain.
# Preserve an explicitly supplied DDS configuration.
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-<CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>100</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>}"
export TURTLEBOT3_MODEL=burger
export ROS_LOG_DIR="$_sta_workspace/log/ros"
unset _sta_workspace
