"""Opt-in ROS tests with virtual odometry on isolated topics; no real robot."""
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytestmark = pytest.mark.skipif(os.environ.get('STA_ROS_TESTS') != '1',
                                reason='Opt-in isolated ROS adapter tests')


@pytest.fixture
def blower_node(monkeypatch, tmp_path, request):
    import rclpy
    from rclpy.time import Time
    from nav_msgs.msg import Odometry
    from sta_controller.turtlebot3_controller import DEFAULTS, TurtleBotController
    rclpy.init()
    requested = getattr(request, 'param', False)
    overrides = dict(disturbance_recovery=True, go_to_start=requested if isinstance(requested, bool) else True,
                     hold_on_pose_deviation=True, recovery_wait_time=4.,
                     start_x=1., start_y=1., start_yaw=0.,
                     check_robot_connection=False, command_type='twist',
                     cmd_vel_topic='/sta_blower_test/cmd', odom_topic='/sta_blower_test/odom',
                     experiment_duration=3., enable_logging=True,
                     output_directory=str(tmp_path), wall_timeout=10., trajectory_ramp_time=0.)
    if isinstance(requested, dict):
        overrides.update(requested)
    for key, value in overrides.items():
        monkeypatch.setitem(DEFAULTS, key, value)
    node = TurtleBotController()
    node.timer.cancel(); node.watchdog.cancel()
    now = [node.get_clock().now().nanoseconds*1e-9]
    monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(
        now=lambda: Time(nanoseconds=int(now[0]*1e9))))
    commands = []
    publish = node._publish
    def record_command(v, w):
        commands.append((v, w))
        publish(v, w)
    monkeypatch.setattr(node, '_publish', record_command)

    def feed(pose, measured=(0., 0.), stamp_offset=0.):
        now[0] += 1/30
        msg = Odometry()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int((now[0]+stamp_offset)*1e9), 10**9)
        msg.header.frame_id, msg.child_frame_id = 'odom', 'base_footprint'
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(pose[0]), float(pose[1])
        msg.pose.pose.orientation.z = math.sin(pose[2]/2)
        msg.pose.pose.orientation.w = math.cos(pose[2]/2)
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = measured
        node._odometry(msg)
        node._control()
    try:
        yield node, feed, now, commands
    finally:
        node.close(); node.destroy_node(); rclpy.shutdown()


@pytest.mark.parametrize('blower_node', [dict(go_to_start=False, trajectory_ramp_time=2.),
                                       dict(go_to_start=True, trajectory_ramp_time=2.)], indirect=True)
def test_native_odom_push_holds_reference_then_finishes_and_logs(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    pose, pushed, gap = [1., 1., 0.], False, False
    held_reference = None
    for _ in range(1800):
        if node.recovery.reference_elapsed >= .25 and not gap:
            now[0] += .3
            node._control()
            assert not node.done and commands[-1] == (0., 0.)
            gap = True
        if node.recovery.reference_elapsed >= .5 and not pushed:
            pose[1] += .15
            pose[2] += .4
            pushed = True
        states = node.controller.z1, node.controller.z2
        feed(pose, node.previous)
        assert not node.fault_reason
        if node.recovery.active:
            if held_reference is None:
                held_reference = node.recovery.reference_elapsed
            assert node.recovery.reference_elapsed == held_reference
            assert (node.controller.z1, node.controller.z2) == states
        elif held_reference is not None:
            held_reference = None
        if node.done:
            break
        v, w = node.previous
        pose[0] += v*math.cos(pose[2])/30
        pose[1] += v*math.sin(pose[2])/30
        pose[2] += w/30
    else:
        pytest.fail('Recovery mode failed to finish')
    assert pushed and node.recovery.complete and node.phase == 'complete'
    assert node.recovery.reference_elapsed == 3.
    node.close()
    status = json.loads(node.log_path.with_suffix('.status.json').read_text())
    assert status['completed'] and status['recovery_paused_seconds'] > 0
    assert gap and len(status['feedback_holds']) == 1 and status['feedback_holds'][0]['resumed']
    disturbances = [e for e in status['recovery_events'] if e['reason'] == 'pose_deviation']
    assert len(disturbances) == 1 and disturbances[0]['recovered']
    assert (disturbances[0]['wait_ended_elapsed']-disturbances[0]['wait_started_elapsed']
            >= node.p['recovery_wait_time']-1e-6)
    rows = list(csv.DictReader(node.log_path.open()))
    recovering = [row for row in rows if row['recovering'] == '1']
    assert recovering and all(not row['u1'] for row in recovering)
    waiting = [row for row in recovering if row['recovery_waiting'] == '1']
    assert waiting and all(float(row['v_raw']) == float(row['omega_raw']) == 0. for row in waiting)
    assert all(float(b['elapsed']) > float(a['elapsed']) for a, b in zip(rows, rows[1:]))
    assert commands[-1] == (0., 0.)


def test_wait_brakes_then_holds_zero_for_configured_duration_before_recovery(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.))
    node.previous = (.08, .2)
    states = node.controller.z1, node.controller.z2
    held = None
    saw_braking = False
    for _ in range(math.ceil((node.p['recovery_wait_time']+2.)*30)):
        previous = node.previous
        feed((1., 1.2, .4), previous)
        assert not node.fault_reason
        assert (node.controller.z1, node.controller.z2) == states
        if held is None:
            held = node.recovery.reference_elapsed
        assert node.recovery.reference_elapsed == held
        assert abs(node.previous[0]-previous[0]) <= node.p['max_linear_acceleration']/30+1e-6
        assert abs(node.previous[1]-previous[1]) <= node.p['max_angular_acceleration']/30+1e-6
        if not node.recovery.waiting:
            break
        assert node.phase == 'waiting_after_disturbance'
        assert node.recovery.command.v == node.recovery.command.omega == 0.
        if node.recovery.events[-1]['wait_started_elapsed'] is None:
            saw_braking = True
        else:
            assert commands[-1] == (0., 0.)
    else:
        pytest.fail('Stopped disturbance wait did not end')
    assert saw_braking and node.recovery.active and node.phase == 'recovering_disturbance'
    event = node.recovery.events[-1]
    assert event['wait_ended_elapsed']-event['wait_started_elapsed'] >= node.p['recovery_wait_time']-1e-6
    assert commands[-1] != (0., 0.)


def test_recovery_still_stops_on_stale_odometry(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.))
    feed((1., 1.2, .4))
    assert node.recovery.active
    now[0] += .5
    node._control()
    assert node.done and 'odometry' in node.fault_reason.lower()
    assert not node.recovery.complete
    assert commands[-1] == (0., 0.)


def test_recovery_timeout_latches_zero_command(blower_node):
    node, feed, now, commands = blower_node
    node.recovery.timeout = .2
    feed((1., 1., 0.))
    for _ in range(10):
        feed((1., 1.2, .4))
    assert node.done and 'recovery timed out' in node.fault_reason
    assert not node.recovery.complete and commands[-1] == (0., 0.)


def test_short_odometry_gap_holds_zero_then_resumes_same_reference(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    feed((1., 1., 0.))
    feed((1., 1., 0.))
    reference_time = node.recovery.reference_elapsed
    states, rows = (node.controller.z1, node.controller.z2), node.rows
    now[0] += .27  # Reproduces the measured 0.2667 s failure.
    node._control()
    assert not node.done and node.phase == 'waiting_for_fresh_odometry'
    assert node.feedback_hold is not None and commands[-1] == (0., 0.)
    now[0] += .3
    node._control()
    for index in range(3):
        feed((1., 1., 0.))
        assert not node.done and commands[-1] == (0., 0.)
        assert node.rows == rows
        assert (node.controller.z1, node.controller.z2) == states
        if index < 2:
            assert node.feedback_hold is not None
    assert node.feedback_hold is None and node.feedback_holds[-1]['resumed']
    assert node.feedback_paused_seconds > .6
    feed((1., 1., 0.))
    assert node.rows == rows+1 and not node.done
    assert node.recovery.reference_elapsed-reference_time == pytest.approx(1/30, abs=1e-6)
    assert abs(commands[-1][0]) <= node.p['max_linear_acceleration']/30+1e-6
    assert abs(commands[-1][1]) <= node.p['max_angular_acceleration']/30+1e-6


def test_sustained_odometry_loss_still_latches_zero(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    feed((1., 1., 0.)); feed((1., 1., 0.))
    now[0] += .27
    node._control()
    now[0] += 1.8
    node._control()
    assert node.done and 'bounded feedback wait' in node.fault_reason
    assert commands[-1] == (0., 0.) and not node.feedback_holds[-1]['resumed']
    feed((1., 1., 0.))
    assert node.done  # A subsequent packet cannot revive a latched fault.


def test_fresh_late_packets_cannot_bypass_wall_deadline(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    feed((1., 1., 0.)); feed((1., 1., 0.))
    now[0] += .27
    node._control()
    node.feedback_hold['started_wall'] -= 3.
    feed((1., 1., 0.))
    assert node.done and commands[-1] == (0., 0.)


def test_gap_during_pose_recovery_preserves_target_and_settling(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    feed((1., 1., 0.)); feed((1., 1.2, .4))
    assert node.recovery.active
    for _ in range(10):
        feed((1., 1.2, .4))
    assert node.recovery.wait_stopped_for > 0.
    target = node.recovery.held_reference
    node.recovery.acquisition.settled_for = .4
    now[0] += .27
    node._control()
    for _ in range(3):
        feed((1., 1.2, .4))
    assert node.feedback_hold is None and node.recovery.active
    assert node.recovery.held_reference == target
    assert node.recovery.acquisition.settled_for == 0.
    assert node.recovery.waiting and node.recovery.wait_stopped_for == 0.
    assert node.recovery.events[-1]['wait_started_elapsed'] is None
    feed((1., 1.2, .4))
    assert not node.done and node.recovery.held_reference == target


def test_wall_watchdog_holds_zero_then_latches_on_sustained_feedback_loss(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    feed((1., 1., 0.)); feed((1., 1., 0.))
    now[0] += .27
    node._watchdog()
    assert not node.done and node.feedback_hold is not None
    assert commands[-1] == (0., 0.)
    now[0] += 1.8
    node._watchdog()
    assert node.done and 'bounded feedback wait' in node.fault_reason


@pytest.mark.parametrize('blower_node', [True], indirect=True)
def test_feedback_gap_during_start_acquisition_does_not_advance_trajectory(blower_node):
    node, feed, now, commands = blower_node
    node.p['resume_after_odom_gap'] = True
    feed((1., 1., 0.)); feed((1., 1., 0.))
    assert node.start_time is None
    now[0] += .27
    node._control()
    for _ in range(3):
        feed((1., 1., 0.))
    assert node.feedback_hold is None and node.start_time is None
    assert node.acquisition.settled_for == 0.
    for _ in range(18):
        feed((1., 1., 0.))
    assert node.start_time is not None and not node.done
    assert node.tracking_feedback_paused_seconds == 0.
    assert node.recovery.reference_elapsed < .1


@pytest.mark.parametrize('blower_node', [dict(
    trajectory_ramp_time=2., start_position_tolerance=.005, start_yaw_tolerance=.03)], indirect=True)
def test_tight_start_and_smooth_endpoint_finish_without_turning_around(blower_node):
    node, feed, now, commands = blower_node
    pose = [.983, .983, 0.]
    for _ in range(1800):
        measured = tuple(int(v*100)/100. for v in node.previous)
        feed(pose, measured)
        assert not node.fault_reason
        if node.start_time is not None and node.rows == 0:
            assert math.hypot(pose[0]-1., pose[1]-1.) <= .005
        if node.done:
            break
        v, w = (int(v*100)/100. for v in node.previous)
        pose[0] += v*math.cos(pose[2])/30
        pose[1] += v*math.sin(pose[2])/30
        pose[2] += w/30
    assert node.done and node.recovery.complete and commands[-1] == (0., 0.)
    final = node.recovery.events[-1]
    assert final['reason'] == 'finish_alignment' and final['recovery_seconds'] < 2.
    assert final['peak_position_error_m'] < .02
    assert final['peak_heading_error_rad'] < .1
    assert len(node.recovery.events) == 1


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, trajectory_ramp_time=2., timed_disturbance=True,
    hold_on_pose_deviation=hold, rejoin_on_pose_deviation=rejoin,
    timed_disturbance_start=.5, timed_disturbance_end=1.1)
    for hold, rejoin in ((False, False), (False, True), (True, False))], indirect=True)
def test_timed_command_deviates_returns_and_completes_without_disturbance_wait(blower_node):
    node, feed, now, commands = blower_node
    pose, injected, held_target = [1., 1., 0.], False, None
    for _ in range(2400):
        previous = node.previous
        feed(pose, previous)
        assert not node.fault_reason
        if node.recovery.injecting:
            injected = True
            held_target = node.recovery.held_reference
            assert node.phase == 'timed_disturbance'
            assert not node.recovery.waiting
        if node.recovery.active and node.recovery.events[-1]['reason'] == 'timed_command_disturbance':
            assert node.recovery.held_reference == held_target
        if node.done:
            break
        assert abs(node.previous[0]-previous[0]) <= .2/30+1e-6
        assert abs(node.previous[1]-previous[1]) <= 1./30+1e-6
        v, w = node.previous
        pose[0] += v*math.cos(pose[2])/30
        pose[1] += v*math.sin(pose[2])/30
        pose[2] += w/30
    assert injected and node.done and node.recovery.complete
    node.close()
    status = json.loads(node.log_path.with_suffix('.status.json').read_text())
    assert status['timed_disturbance_enabled'] and status['timed_disturbance_fired']
    assert [e['reason'] for e in status['recovery_events']] == ['timed_command_disturbance', 'finish_alignment']
    event = status['recovery_events'][0]
    assert event['recovered'] and event['wait_time_seconds'] == 0.
    assert event['wait_started_elapsed'] is event['wait_ended_elapsed'] is None
    assert event['injection_ended_elapsed']-event['started_elapsed'] == pytest.approx(.6, abs=1e-6)
    assert event['final_position_error_m'] <= node.p['recovery_position_tolerance']
    assert event['final_heading_error_rad'] <= node.p['recovery_heading_tolerance']
    rows = list(csv.DictReader(node.log_path.open()))
    injection = [r for r in rows if r['timed_disturbance_active'] == '1']
    assert len(injection) == 18 and all(r['recovery_waiting'] == '0' and not r['u1'] for r in injection)
    assert commands[-1] == (0., 0.)


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, trajectory_ramp_time=2., timed_disturbance=True,
    timed_disturbance_start=0., timed_disturbance_end=1., resume_after_odom_gap=True)], indirect=True)
def test_feedback_gap_during_injection_stops_and_preserves_remaining_duration(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.))
    feed((1., 1., 0.))
    assert node.recovery.injecting
    target = node.recovery.held_reference
    elapsed = node.recovery.events[-1]['started_elapsed']
    now[0] += .3
    node._control()
    assert commands[-1] == (0., 0.) and node.feedback_hold is not None
    for _ in range(3):
        feed((1., 1., 0.))
    assert node.feedback_hold is None and not node.done
    feed((1., 1., 0.))
    assert node.recovery.injecting and node.recovery.held_reference == target
    assert len(node.recovery.events) == 1
    for _ in range(40):
        feed((1., 1., 0.))
        if not node.recovery.injecting:
            break
    assert node.recovery.events[0]['injection_ended_elapsed']-elapsed == pytest.approx(1., abs=1e-5)


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, timed_disturbance=True, timed_disturbance_start=0.,
    timed_disturbance_end=1.)], indirect=True)
def test_stale_feedback_during_timed_motion_latches_stop(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.))
    feed((1., 1., 0.))
    assert node.recovery.injecting
    now[0] += .5
    node._control()
    assert node.done and 'odometry' in node.fault_reason.lower() and commands[-1] == (0., 0.)
    feed((1., 1., 0.))
    assert node.done and commands[-1] == (0., 0.)


def fixed_pose_hardware_settings():
    path = Path(__file__).parents[1] / 'config/controller_hardware.yaml'
    p = yaml.safe_load(path.read_text())['sta_controller']['ros__parameters']
    keys = ('hold_on_pose_deviation', 'rejoin_on_pose_deviation', 'recovery_wait_time',
            'recovery_position_trigger', 'recovery_heading_trigger',
            'recovery_position_tolerance', 'recovery_heading_tolerance',
            'recovery_settle_time', 'recovery_timeout', 'trajectory_frequency',
            'max_linear_velocity', 'max_angular_velocity', 'max_wheel_speed',
            'max_linear_acceleration', 'max_angular_acceleration', 'trajectory_ramp_time',
            'recovery_restart_ramp_time')
    return dict({k: p[k] for k in keys}, go_to_start=False, experiment_duration=3.,
                hold_on_pose_deviation=True, rejoin_on_pose_deviation=False)


@pytest.mark.parametrize('blower_node', [fixed_pose_hardware_settings()], indirect=True)
def test_hardware_blower_fixed_target_is_returned_to_before_reference_resumes(blower_node):
    node, feed, now, commands = blower_node
    assert node.recovery.hold_on_pose_deviation and not node.recovery.rejoin_on_pose_deviation
    pose, measured, pushed, held = [1., 1., 0.], (0., 0.), False, None
    for _ in range(2400):
        if node.recovery.reference_elapsed >= .5 and not pushed:
            pose[1] += .15
            pose[2] += .4
            pushed = True
        was_active = node.recovery.active
        feed(pose, measured)
        assert not node.fault_reason
        assert not node.recovery.rejoining and not node.recovery.waiting
        if node.recovery.active:
            snapshot = node.recovery.held_reference, node.recovery.reference_elapsed
            if held is None:
                held = snapshot
            assert snapshot == held
        if was_active and not node.recovery.active:
            event = node.recovery.events[-1]
            assert event['recovered']
            assert event['final_position_error_m'] <= node.p['recovery_position_tolerance']
            assert event['final_heading_error_rad'] <= node.p['recovery_heading_tolerance']
            held = None
        if node.done:
            break
        measured = tuple(int(value*100)/100. for value in node.previous)
        v, w = measured
        pose[0] += v*math.cos(pose[2])/30
        pose[1] += v*math.sin(pose[2])/30
        pose[2] += w/30
    assert pushed and node.done and node.recovery.complete
    assert commands[-1] == (0., 0.)
    node.close()
    status = json.loads(node.log_path.with_suffix('.status.json').read_text())
    assert status['hold_on_pose_deviation'] and not status['rejoin_on_pose_deviation']
    events = [e for e in status['recovery_events'] if e['reason'] == 'pose_deviation']
    assert events and all(e['recovered'] and e['wait_time_seconds'] == 0. for e in events)
    rows = list(csv.DictReader(node.log_path.open()))
    for event in events:
        held_rows = [r for r in rows if event['started_elapsed'] <= float(r['elapsed']) < event['ended_elapsed']]
        assert held_rows
        assert all(r['recovering'] == '1' and r['path_rejoining'] == '0' for r in held_rows)
        assert all(float(r['reference_elapsed']) == event['reference_elapsed'] for r in held_rows)
        assert all([float(r[k]) for k in ('xd', 'yd', 'theta_d')] == event['target_pose'] for r in held_rows)


def continuous_hardware_settings():
    path = Path(__file__).parents[1] / 'config/controller_hardware.yaml'
    parameters = yaml.safe_load(path.read_text())['sta_controller']['ros__parameters']
    keys = ('hold_on_pose_deviation', 'rejoin_on_pose_deviation', 'recovery_wait_time', 'trajectory_frequency',
            'max_linear_velocity', 'max_angular_velocity', 'max_wheel_speed',
            'max_linear_acceleration', 'max_angular_acceleration', 'trajectory_ramp_time')
    return dict({k: parameters[k] for k in keys}, go_to_start=False, experiment_duration=35.,
                hold_on_pose_deviation=False, rejoin_on_pose_deviation=True)


@pytest.mark.parametrize('blower_node', [continuous_hardware_settings()], indirect=True)
def test_blower_rejoins_local_path_under_force_then_resumes_reference(blower_node):
    node, feed, now, commands = blower_node
    pose, measured = [1., 1., 0.], (0., 0.)
    for i in range(2400):
        elapsed, phase = i/30., node.recovery.reference_elapsed
        was_rejoining = node.recovery.rejoining
        feed(pose, measured)
        assert not node.fault_reason
        force_present = 8. <= elapsed < 28.
        if force_present:
            if not was_rejoining and not node.recovery.rejoining:
                assert node.recovery.reference_elapsed > phase
            assert not node.recovery.active and not node.recovery.waiting
            assert (node.recovery.command is not None) is node.recovery.rejoining
            assert node.recovery.paused_seconds == 0.
        if node.done:
            break
        v, w = (int(value*100)/100. for value in node.previous)
        if force_present:
            w += .18
        measured = v, w
        pose[0] += v*math.cos(pose[2])/30
        pose[1] += v*math.sin(pose[2])/30
        pose[2] += w/30
    assert node.done and node.recovery.complete and commands[-1] == (0., 0.)
    node.close()
    status = json.loads(node.log_path.with_suffix('.status.json').read_text())
    assert not status['hold_on_pose_deviation']
    assert [e['reason'] for e in status['recovery_events']] == ['finish_alignment']
    assert any(e['recovered'] and 8. < e['ended_elapsed'] < 28. for e in status['tracking_error_events'])
    assert all(not e['reference_held'] and e['wait_time_seconds'] == 0. for e in status['tracking_error_events'])
    rows = list(csv.DictReader(node.log_path.open()))
    during_force = [r for r in rows if 8. <= float(r['elapsed']) < 28.]
    assert during_force and any(r['tracking_deviation'] == '1' for r in during_force)
    assert all(r['recovery_waiting'] == '0' for r in during_force)
    captures = [r for r in during_force if r['path_rejoining'] == '1']
    assert captures and all(r['recovering'] == '1' and not r['u1'] and not r['u2'] for r in captures)
    assert any(float(r['v_cmd']) > 0. for r in captures)
    assert any(r['path_rejoining'] == '1' for r in during_force)
    assert any('rejoined_reference_elapsed' in e for e in status['tracking_error_events'])
    assert status['path_recovery_metrics']['recovered'] > 0
    assert status['path_recovery_metrics']['max_recovery_seconds'] < 15.
    assert all(v >= 0. for v, w in commands)
    for event in status['tracking_error_events']:
        assert event['first_target_reference_elapsed'] > event['departure_reference_elapsed']
        assert event['rejoined_reference_elapsed'] >= event['minimum_rejoin_reference_elapsed']


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=acquire, odom_future_tolerance=.05) for acquire in (False, True)], indirect=True)
def test_recorded_25ms_clock_lead_is_accepted_with_one_warning(blower_node, monkeypatch):
    node, feed, now, commands = blower_node
    warnings = []
    monkeypatch.setattr(node.get_logger(), 'warning', warnings.append)
    for _ in range(4):
        feed((1., 1., 0.), stamp_offset=.0254)
    assert not node.done and not node.fault_reason
    assert node.rows > 0 or node.approach_samples > 0
    assert len(warnings) == 1 and '25.4 ms' in warnings[0] and '50 ms' in warnings[0]


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, odom_future_tolerance=.05)], indirect=True)
def test_future_skew_budget_accepts_small_lead_but_latches_beyond_limit(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.), stamp_offset=.049)
    assert not node.done
    feed((1., 1., 0.), stamp_offset=.051)
    assert node.done and 'future tolerance=0.050s' in node.fault_reason
    assert commands[-1] == (0., 0.)
    feed((1., 1., 0.), stamp_offset=.049)
    assert node.done and commands[-1] == (0., 0.)


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, odom_future_tolerance=.02)], indirect=True)
def test_generic_20ms_future_limit_remains_strict(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.), stamp_offset=.0254)
    assert node.done and 'future tolerance=0.020s' in node.fault_reason
    assert commands[-1] == (0., 0.)


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, odom_future_tolerance=.05, resume_after_odom_gap=True)], indirect=True)
def test_feedback_gap_resumes_after_three_fresh_samples_with_small_clock_lead(blower_node):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.), stamp_offset=.0254)
    feed((1., 1., 0.), stamp_offset=.0254)
    now[0] += .31
    node._control()
    assert node.feedback_hold is not None and commands[-1] == (0., 0.) and not node.done
    for i in range(3):
        feed((1., 1., 0.), stamp_offset=.0254)
        if i < 2:
            assert node.feedback_hold is not None
    assert node.feedback_hold is None and node.feedback_holds[-1]['resumed']
    assert not node.done


@pytest.mark.parametrize('blower_node', [dict(
    go_to_start=False, odom_future_tolerance=.05)], indirect=True)
@pytest.mark.parametrize('kind', ['stale', 'backward'])
def test_skew_allowance_does_not_relax_stale_or_backward_timestamp_stops(blower_node, kind):
    node, feed, now, commands = blower_node
    feed((1., 1., 0.), stamp_offset=.0254)
    if kind == 'stale':
        now[0] += .3
        node._control()
    else:
        feed((1., 1., 0.), stamp_offset=-.1)
    assert node.done and 'odometry' in node.fault_reason.lower()
    assert commands[-1] == (0., 0.)
