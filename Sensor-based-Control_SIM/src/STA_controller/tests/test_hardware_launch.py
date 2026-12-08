"""Resolve launch parameters without starting any process or ROS publisher."""
import importlib.util
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters


@pytest.mark.parametrize('blower,timed', [(False, False), (True, False), (False, True), (True, True)])
def test_disturbance_launch_flags_work_independently(blower, timed):
    path = Path(__file__).parents[1] / 'launch/sta_hardware.launch.py'
    spec = importlib.util.spec_from_file_location('hardware_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    context = LaunchContext()
    context.launch_configurations.update(
        blower_test=str(blower).lower(), timed_disturbance=str(timed).lower())
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    controller = next(action for action in description.entities if isinstance(action, Node))
    # Inspect the actual normalized parameter list; do not execute the node.
    parameters = evaluate_parameters(context, controller._Node__parameters)[-1]
    assert parameters['disturbance_recovery'] is (blower or timed)
    assert parameters['resume_after_odom_gap'] is (blower or timed)
    assert parameters['rejoin_on_pose_deviation'] is blower
    assert parameters['hold_on_pose_deviation'] is False
    assert parameters['timed_disturbance'] is timed
