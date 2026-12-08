"""Simulation-only Phase 2 launch from an explicit generated run manifest."""
import json
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler, EmitEvent, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    run = Path(LaunchConfiguration('run_directory').perform(context)).resolve()
    metadata = json.loads((run/'scenario.json').read_text())
    if metadata.get('simulation_only') is not True:
        raise RuntimeError('Phase 2 requires an explicit simulation-only manifest')
    if metadata.get('pose_feedback', {}).get('mode', 'wheel_imu') != 'wheel_imu':
        raise RuntimeError('This launch supports native wheel/IMU feedback only; regenerate the run')
    import os
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or int(os.environ.get('ROS_DOMAIN_ID', 0)) != metadata['ros_domain']:
        raise RuntimeError('Use the experiment runner or the isolated domain specified by the manifest')
    server = ExecuteProcess(cmd=[
        'gzserver', str(run/'world.world'), '-s', 'libgazebo_ros_init.so',
        '-s', 'libgazebo_ros_factory.so', '-s', 'libgazebo_ros_force_system.so',
        '--seed', str(metadata['physics_seed']), '--ros-args', '--params-file', str(run/'gazebo.yaml')],
        output='screen')
    interfaces = Node(package='sta_controller', executable='sta_simulation_interfaces',
                      arguments=['--scenario', str(run/'scenario.json'), '--output', str(run)], output='screen')
    controller = Node(package='sta_controller', executable='sta_phase2_controller',
                      name='sta_controller', parameters=[str(run/'controller.yaml')], output='screen')
    spawn = Node(package='gazebo_ros', executable='spawn_entity.py',
                 arguments=['-entity', 'burger', '-file', str(run/'model.sdf'), '-z', '0.01',
                            '-Y', str(metadata['physical']['initial_yaw'])], output='screen')
    def after_spawn(event, context):
        if event.returncode:
            return [EmitEvent(event=Shutdown(reason='Phase 2 spawn failed'))]
        if metadata.get('probe') or metadata.get('external_controller'):
            return []
        return [controller]
    actions = [server, interfaces,
            RegisterEventHandler(OnProcessExit(target_action=server,
                on_exit=[EmitEvent(event=Shutdown(reason='Gazebo server exited'))])),
            RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=after_spawn)), spawn]
    if LaunchConfiguration('gui').perform(context).lower() == 'true':
        client = ExecuteProcess(cmd=['gzclient'], output='screen')
        actions.extend([RegisterEventHandler(OnProcessExit(target_action=client,
            on_exit=[EmitEvent(event=Shutdown(reason='Gazebo viewer closed'))])), client])
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('run_directory'),
                              DeclareLaunchArgument('gui', default_value='false'),
                              OpaqueFunction(function=start)])
