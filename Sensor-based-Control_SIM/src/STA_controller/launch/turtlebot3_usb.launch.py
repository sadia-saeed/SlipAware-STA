"""OpenCR USB base driver and robot TF only; fused tracking additionally requires the native LiDAR driver."""
from pathlib import Path
import xacro

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    model = LaunchConfiguration('model').perform(context)
    share = Path(get_package_share_directory('turtlebot3_bringup'))
    config = share / 'param' / 'humble' / (model + '.yaml')
    if not config.exists():
        config = share / 'param' / (model + '.yaml')
    description = Path(get_package_share_directory('turtlebot3_description')) / 'urdf' / ('turtlebot3_' + model + '.urdf')
    driver = Node(
        package='turtlebot3_node', executable='turtlebot3_ros', output='screen',
        parameters=[str(config), {'use_sim_time': False, 'namespace': '', 'enable_stamped_cmd_vel': False}],
        arguments=['-i', LaunchConfiguration('usb_port')])
    state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher', output='screen',
        parameters=[{'use_sim_time': False, 'robot_description': xacro.process_file(str(description)).toxml()}])
    return [RegisterEventHandler(OnProcessExit(target_action=driver,
                on_exit=[EmitEvent(event=Shutdown(reason='OpenCR driver exited'))])),
            state_publisher, driver]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model', default_value='burger',
                             choices=['burger', 'waffle', 'waffle_pi']),
        DeclareLaunchArgument('usb_port', default_value='/dev/ttyACM0'),
        OpaqueFunction(function=start),
    ])
