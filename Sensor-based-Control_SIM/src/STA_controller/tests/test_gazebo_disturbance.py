"""Acceptance checks must not confuse post-force or stopped recovery with success."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sta_controller.gazebo_disturbance import covered_by_wrench, make_trial, recovery_during_force


SETTINGS = dict(position_tolerance=.02, heading_tolerance=.08, confirmation_seconds=.5)


def test_wrench_confirmation_requires_uninterrupted_accepted_intervals():
    assert covered_by_wrench(1., 1.1, [(1., 1.055), (1.05, 1.105)])
    assert not covered_by_wrench(1., 1.1, [(1., 1.04), (1.06, 1.105)])
    assert not covered_by_wrench(1., 1.1, [])


@pytest.mark.parametrize('force_end,stop,expected', [(20., False, True), (10., False, False), (20., True, False)])
def test_only_moving_recovery_before_force_removal_satisfies_the_goal(force_end, stop, expected):
    t = np.arange(0., 20., .1)
    position = np.where((t >= 5.) & (t < 12.), .1, .001)
    heading = np.zeros_like(t)
    speed = np.full_like(t, .08)
    if stop:
        speed[(t >= 7.) & (t < 8.)] = 0.
    result = recovery_during_force(t, position, heading, speed, speed, SETTINGS, [(4., force_end)])
    assert result['detected']
    assert (result['recovered_while_force_active'] and result['continuous_forward_motion']) is expected


def test_trial_uses_hardware_moving_capture_and_keeps_injection_out_of_control():
    package = Path(__file__).parents[1]
    settings = yaml.safe_load((package/'config/gazebo_disturbance.yaml').read_text())
    settings['controller_mode'] = 'moving_capture'
    config, trial = make_trial(settings, assets_directory='/tmp/assets-resolved-later')
    p = trial['controller_overrides']
    assert p['use_sim_time'] and p['disturbance_recovery']
    assert not p['hold_on_pose_deviation'] and p['rejoin_on_pose_deviation']
    assert p['recovery_wait_time'] == 0. and not p['timed_disturbance']
    assert trial['physical']['blower']['enabled']
    assert trial['physical']['odometry_mode'] == 'wheel_imu'
    assert trial['duration'] == pytest.approx(52.35987756)
    assert config['simulation']['ros_domain'] not in (0, 30, 83)
    _, baseline = make_trial(settings, baseline=True, assets_directory='/tmp/assets-resolved-later')
    assert not baseline['physical']['blower']['enabled']
    assert baseline['controller_overrides'] == p


def test_position_recovery_requires_a_real_position_excursion_not_only_yaw():
    t = np.arange(0., 20., .1)
    position, speed = np.full_like(t, .003), np.full_like(t, .08)
    heading = np.where((t >= 5.) & (t < 12.), .2, 0.)
    settings = dict(SETTINGS, require_position_excursion=True, departure_position_threshold=.03)
    result = recovery_during_force(t, position, heading, speed, speed, settings, [(4., 18.)])
    assert not result['detected'] and not result['recovered_while_force_active']


def test_sta_mode_keeps_correction_in_sta_and_disables_capture_switch():
    package = Path(__file__).parents[1]
    settings = yaml.safe_load((package/'config/gazebo_disturbance.yaml').read_text())
    settings['controller_mode'] = 'sta'
    _, trial = make_trial(settings, assets_directory='/tmp/assets-resolved-later')
    p = trial['controller_overrides']
    assert not p['rejoin_on_pose_deviation'] and not p['hold_on_pose_deviation']
    assert not p['timed_disturbance'] and p['recovery_wait_time'] == 0.
    assert 'Continuous STA' in trial['recovery_controller']
    settings['controller_mode'] = 'invalid'
    with pytest.raises(ValueError, match='controller_mode'):
        make_trial(settings, assets_directory='/tmp/assets-resolved-later')


@pytest.mark.parametrize('boost', [dict(boost_duration=-1.), dict(boost_duration=40.),
                                  dict(boost_torque=[0.,0.,float('nan')]),
                                  dict(boost_torque=[0.,0.])])
def test_invalid_gust_profile_cannot_start_gazebo(boost):
    package = Path(__file__).parents[1]
    settings = yaml.safe_load((package/'config/gazebo_disturbance.yaml').read_text())
    settings['disturbance'].update(boost)
    with pytest.raises(ValueError, match='boost'):
        make_trial(settings, assets_directory='/tmp/assets-resolved-later')


def test_invalid_disturbance_cannot_start_a_trial():
    package = Path(__file__).parents[1]
    settings = yaml.safe_load((package/'config/gazebo_disturbance.yaml').read_text())
    for changes in (dict(duration=-1.), dict(start=float('nan')), dict(duration=100.)):
        invalid = deepcopy(settings)
        invalid['disturbance'].update(changes)
        with pytest.raises(ValueError):
            make_trial(invalid, assets_directory='/tmp/assets-resolved-later')


def test_simulation_telemetry_uses_the_actual_moving_capture_target(monkeypatch):
    pytest.importorskip('rclpy')
    from sta_controller.simulation_interfaces import SimulationController
    from sta_controller.turtlebot3_controller import TurtleBotController
    from sta_controller.trajectory import FigureEight
    node = object.__new__(SimulationController)
    node.last_control = 0.
    node.start_time = None
    node.done = False
    node.epoch_published = False
    node.current_reference = FigureEight().sample(2.)
    references, epochs = [], []
    node.reference_publisher = SimpleNamespace(publish=references.append)
    node.epoch_publisher = SimpleNamespace(publish=epochs.append)

    def control(self):
        self.start_time = 10.
        self.last_control = 15.

    monkeypatch.setattr(TurtleBotController, '_control_impl', control)
    node._control_impl()
    assert epochs[0].data == 10.
    assert references[0].pose.pose.position.x == node.current_reference.x
    assert references[0].pose.pose.position.y == node.current_reference.y
    assert references[0].twist.twist.linear.x == node.current_reference.v


def test_rviz_marker_shows_tracking_clock_and_nonzero_load_after_the_gust():
    pytest.importorskip('rclpy')
    from nav_msgs.msg import Odometry
    from sta_controller.simulation_interfaces import TruthAndBlower
    package = Path(__file__).parents[1]
    settings = yaml.safe_load((package/'config/gazebo_disturbance.yaml').read_text())
    settings['disturbance'].update(torque=[0.,0.,.3], boost_torque=[0.,0.,.25], boost_duration=.35)
    _, trial = make_trial(settings, assets_directory='/tmp/assets-resolved-later')
    node = object.__new__(TruthAndBlower)
    node.metadata = dict(controller_parameters=trial['controller_overrides'])
    node.blower = trial['physical']['blower']
    node.truth = Odometry()
    node.truth.pose.pose.orientation.w = 1.
    node.epoch = None
    node.accepted = 0
    messages = []
    node.marker_publisher = SimpleNamespace(publish=messages.append)
    node.publish_disturbance_marker(5.)
    assert 'Approaching reference start' in messages[-1].text
    node.epoch = 0.
    node.publish_disturbance_marker(8.1)
    assert '0.55 N m' in messages[-1].text and 'ON' in messages[-1].text
    node.publish_disturbance_marker(8.36)
    assert '0.3 N m' in messages[-1].text and 'ON' in messages[-1].text
    node.publish_disturbance_marker(40.1)
    assert 'OFF' in messages[-1].text and 'Yaw torque = 0 N m' in messages[-1].text
    assert all(marker.header.frame_id == 'odom' for marker in messages)
