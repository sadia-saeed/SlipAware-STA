"""Synthetic measured-pose disturbances; these are not physical blower trials."""
import math
import csv
from pathlib import Path

import pytest
import yaml

from sta_controller.disturbance_recovery import DisturbanceRecovery
from sta_controller.super_twisting import SuperTwisting, limit_command, wrap_angle
from sta_controller.trajectory import FigureEight


def test_measured_pushes_recover_and_finish_the_full_reference_with_limits():
    trajectory = FigureEight()
    trajectory.align(1., 1., 0.)
    recovery = DisturbanceRecovery()
    sta = SuperTwisting(.12, .01, .4, .03)
    pose, previous, dt = [1., 1., 0.], (0., 0.), 1/30
    pushes = [15., 45.]
    held_pose = None
    for index in range(7200):
        elapsed = index*dt
        if pushes and recovery.reference_elapsed >= pushes[0] and not recovery.active:
            pushes.pop(0)
            pose[0] -= .15*math.sin(pose[2])
            pose[1] += .15*math.cos(pose[2])
            pose[2] += .4
        was_active = recovery.active
        sta_states = sta.z1, sta.z2
        stopped = abs(previous[0]) < .003 and abs(previous[1]) < .02
        ref = recovery.update(elapsed, dt, pose, trajectory, trajectory.period, stopped)
        if recovery.command is not None:
            if held_pose is None:
                held_pose = (ref.x, ref.y, ref.theta, recovery.reference_elapsed)
            assert (ref.x, ref.y, ref.theta, recovery.reference_elapsed) == held_pose
            assert ref.v == ref.omega == 0.
            assert (sta.z1, sta.z2) == sta_states
            target = recovery.command.v, recovery.command.omega
        else:
            held_pose = None
            control = sta.update(pose, ref, dt)
            target = control.v, control.omega
        if was_active and not recovery.active:
            sta.reset()
            held_pose = None
        command = limit_command(*target, *previous, dt, .12, .8, .1, .6, .16, .14)
        assert abs(command.v) <= .12 and abs(command.omega) <= .8
        assert abs(command.v-previous[0]) <= .1*dt+1e-12
        assert abs(command.omega-previous[1]) <= .6*dt+1e-12
        assert abs(command.v)+.08*abs(command.omega) <= .14+1e-12
        previous = command.v, command.omega
        pose[0] += command.v*math.cos(pose[2])*dt
        pose[1] += command.v*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+command.omega*dt)
        if recovery.complete:
            break
    else:
        pytest.fail('Failed to recover and finish within the synthetic 240 s budget')
    disturbances = [event for event in recovery.events if event['reason'] == 'pose_deviation']
    assert len(disturbances) == 2 and not pushes
    assert all(event['recovered'] for event in recovery.events)
    assert all(event['initial_position_error_m'] >= .08 for event in disturbances)
    assert all(event['wait_ended_elapsed']-event['wait_started_elapsed'] >= recovery.wait_time-1e-10
               for event in disturbances)
    assert recovery.reference_elapsed == pytest.approx(trajectory.period)
    assert elapsed > trajectory.period and recovery.paused_seconds > 0.
    endpoint = trajectory.sample(trajectory.period)
    assert math.hypot(endpoint.x-pose[0], endpoint.y-pose[1]) <= .02
    assert abs(wrap_angle(endpoint.theta-pose[2])) <= .08


def test_unobserved_slip_cannot_trigger_recovery():
    recovery, trajectory = DisturbanceRecovery(), FigureEight()
    ref = trajectory.sample(1.)
    # /odom still reports the reference pose even if the real body has slipped.
    actual = recovery.update(1., 1/30, (ref.x, ref.y, ref.theta), trajectory, trajectory.period)
    assert not recovery.active and not recovery.events
    assert actual == ref


def test_small_endpoint_overshoot_settles_without_turning_back_or_relaxing_path_recovery():
    trajectory = FigureEight()
    recovery = DisturbanceRecovery(hold_on_pose_deviation=False,
                                  rejoin_on_pose_deviation=True,
                                  position_trigger=.015, position_tolerance=.005,
                                  finish_position_tolerance=.01, wait_time=0.)
    ref = trajectory.sample(trajectory.period)
    pose = (ref.x + .006 * math.cos(ref.theta),
            ref.y + .006 * math.sin(ref.theta), ref.theta)
    for i in range(20):
        recovery.update(trajectory.period + i/30, 1/30, pose,
                        trajectory, trajectory.period, stopped=True)
        assert recovery.command.v == 0. and recovery.command.omega == 0.
        if recovery.complete:
            break
    assert recovery.complete and recovery.position_tolerance == .005
    assert recovery.events[-1]['reason'] == 'finish_alignment'
    assert recovery.events[-1]['acceptance_position_m'] == .01


@pytest.mark.parametrize('timed_disturbance', [False, True])
@pytest.mark.parametrize('motor_lag', [0., .15, .30])
def test_optional_held_pose_mode_returns_before_resuming(timed_disturbance, motor_lag):
    p = yaml.safe_load((Path(__file__).parents[1] / 'config/controller_hardware.yaml').read_text())['sta_controller']['ros__parameters']
    p.update(hold_on_pose_deviation=True, rejoin_on_pose_deviation=False)
    trajectory = FigureEight(p['trajectory_amplitude_x'], p['trajectory_amplitude_y'], p['trajectory_frequency'])
    trajectory.align(p['start_x'], p['start_y'], p['start_yaw'])
    recovery = DisturbanceRecovery(
        p['recovery_position_trigger'], p['recovery_heading_trigger'],
        p['recovery_position_tolerance'], p['recovery_heading_tolerance'],
        p['recovery_settle_time'], p['recovery_timeout'],
        hold_on_pose_deviation=p['hold_on_pose_deviation'],
        rejoin_on_pose_deviation=p['rejoin_on_pose_deviation'],
        wait_time=p['recovery_wait_time'], ramp_time=p['trajectory_ramp_time'],
        restart_ramp_time=p['recovery_restart_ramp_time'],
        timed_disturbance=timed_disturbance,
        approach_options=dict(max_v=p['approach_max_linear_velocity'],
                              max_omega=p['approach_max_angular_velocity'],
                              min_v=p['approach_min_linear_velocity']))
    sta = SuperTwisting(p['k11'], p['k12'], p['k21'], p['k22'])
    pose, previous, measured, dt = [.5, .5, 0.], (0., 0.), (0., 0.), 1/30
    actuator = (0., 0.)
    pushed, held = False, None
    for index in range(9000):
        elapsed = index*dt
        if elapsed >= 8. and not pushed:
            pose[1] += .10
            pose[2] += .35
            pushed = True
        was_active = recovery.active
        stopped = (abs(previous[0]) < .003 and abs(previous[1]) < .02 and
                   abs(measured[0]) < .015 and abs(measured[1]) < .05)
        ref = recovery.update(elapsed, dt, pose, trajectory, trajectory.period, stopped)
        assert not recovery.rejoining and not recovery.waiting
        if recovery.command is not None:
            snapshot = ref.x, ref.y, ref.theta, recovery.reference_elapsed
            if held is None:
                held = snapshot
            assert snapshot == held
            assert ref.v == ref.omega == 0.
            raw = recovery.command.v, recovery.command.omega
        else:
            held = None
            control = sta.update(pose, ref, dt)
            raw = control.v, control.omega
        if was_active and not recovery.active:
            assert stopped
            assert math.hypot(ref.x-pose[0], ref.y-pose[1]) <= p['recovery_position_tolerance']
            assert abs(wrap_angle(ref.theta-pose[2])) <= p['recovery_heading_tolerance']
            sta.reset()
            held = None
        limited = limit_command(*raw, *previous, dt,
                                p['max_linear_velocity'], p['max_angular_velocity'],
                                p['max_linear_acceleration'], p['max_angular_acceleration'],
                                p['wheel_separation'], p['max_wheel_speed'])
        previous = limited.v, limited.omega
        quantized = tuple(int(value*100)/100. for value in previous)
        actuator = tuple(old+(new-old)*min(1., dt/motor_lag) for old, new in zip(actuator, quantized)) if motor_lag else quantized
        v, w = actuator
        if 8. <= elapsed < 12.:
            w += .18  # Force continues while the target must stay fixed.
        measured = v, w
        pose[0] += v*math.cos(pose[2])*dt
        pose[1] += v*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+w*dt)
        if recovery.complete:
            break
    else:
        pytest.fail('Fixed-pose blower recovery did not finish the full trajectory')
    assert pushed and recovery.reference_elapsed == trajectory.period
    assert len([e for e in recovery.events if e['reason'] == 'pose_deviation']) == 1
    assert all(e['recovered'] for e in recovery.events)
    assert not recovery.tracking_error_events
    assert recovery.timed_fired is timed_disturbance
    assert all(e['wait_time_seconds'] == 0. for e in recovery.events)


def test_continuing_disturbance_times_out_without_completing():
    recovery, trajectory = DisturbanceRecovery(timeout=1., wait_time=0.), FigureEight()
    ref = trajectory.sample(2.)
    pose = ref.x+.2, ref.y, ref.theta
    recovery.update(2., .1, pose, trajectory, trajectory.period)
    with pytest.raises(TimeoutError, match='recovery timed out'):
        recovery.update(3.1, .1, pose, trajectory, trajectory.period)
    assert not recovery.complete and not recovery.events[-1]['recovered']


def test_recovery_needs_continuous_in_band_and_stopped_pose():
    recovery, trajectory = DisturbanceRecovery(settle_time=.3, wait_time=0.), FigureEight()
    ref = trajectory.sample(2.)
    recovery.update(2., .1, (ref.x+.2, ref.y, ref.theta), trajectory, trajectory.period)
    pose = ref.x, ref.y, ref.theta
    recovery.update(2.1, .1, pose, trajectory, trajectory.period, True)
    recovery.update(2.2, .1, pose, trajectory, trajectory.period, False)
    for elapsed in (2.3, 2.4):
        recovery.update(elapsed, .1, pose, trajectory, trajectory.period, True)
        assert recovery.active
    recovery.update(2.5, .1, pose, trajectory, trajectory.period, True)
    assert not recovery.active and recovery.events[-1]['recovered']
    assert recovery.reference_elapsed == 2.


@pytest.mark.parametrize('wait_time', [1., 4.])
def test_wait_starts_only_after_stopping_and_keeps_the_same_reference(wait_time):
    recovery, trajectory = DisturbanceRecovery(wait_time=wait_time), FigureEight()
    ref = trajectory.sample(2.)
    pose = ref.x+.2, ref.y, ref.theta
    for index in range(11):
        # The first second is braking, so none of it counts toward the wait.
        actual = recovery.update(2.+index*.1, .1, pose, trajectory, trajectory.period, False)
        assert recovery.waiting and recovery.wait_stopped_for == 0.
        assert (actual.x, actual.y, actual.theta) == (ref.x, ref.y, ref.theta)
        assert recovery.command.v == recovery.command.omega == 0.
        assert recovery.reference_elapsed == 2.
    for index in range(round(wait_time/.1)):
        recovery.update(3.1+index*.1, .1, pose, trajectory, trajectory.period, True)
        assert recovery.waiting
        assert recovery.command.v == recovery.command.omega == 0.
    recovery.update(3.1+wait_time, .1, pose, trajectory, trajectory.period, True)
    assert not recovery.waiting and recovery.active
    assert (recovery.command.v, recovery.command.omega) != (0., 0.)
    event = recovery.events[-1]
    assert event['wait_ended_elapsed']-event['wait_started_elapsed'] == pytest.approx(wait_time)
    assert recovery.reference_elapsed == 2.


@pytest.mark.parametrize('wait_time', [1., 4.])
def test_motion_during_wait_restarts_the_configured_stopped_interval(wait_time):
    recovery, trajectory = DisturbanceRecovery(wait_time=wait_time), FigureEight()
    ref = trajectory.sample(2.)
    pose = ref.x+.2, ref.y, ref.theta
    for index in range(7):
        recovery.update(2.+index*.1, .1, pose, trajectory, trajectory.period, True)
    assert recovery.wait_stopped_for == pytest.approx(.6)
    recovery.update(2.7, .1, pose, trajectory, trajectory.period, False)
    assert recovery.wait_stopped_for == 0.
    assert recovery.events[-1]['wait_started_elapsed'] is None
    for index in range(round(wait_time/.1)):
        recovery.update(2.8+index*.1, .1, pose, trajectory, trajectory.period, True)
        assert recovery.waiting
    recovery.update(2.8+wait_time, .1, pose, trajectory, trajectory.period, True)
    assert not recovery.waiting
    assert recovery.events[-1]['wait_started_elapsed'] == pytest.approx(2.8)


def test_final_alignment_does_not_add_a_disturbance_wait():
    recovery, trajectory = DisturbanceRecovery(), FigureEight()
    ref = trajectory.sample(trajectory.period)
    pose = ref.x, ref.y, ref.theta
    for index in range(6):
        recovery.update(trajectory.period+index*.1, .1, pose, trajectory, trajectory.period, True)
        assert not recovery.waiting
    assert recovery.complete
    event = recovery.events[-1]
    assert event['reason'] == 'finish_alignment' and event['wait_time_seconds'] == 0.
    assert event['wait_started_elapsed'] is event['wait_ended_elapsed'] is None


@pytest.mark.parametrize('parameters', [dict(position_trigger=.01), dict(heading_trigger=.05),
                                       dict(timeout=.1), dict(position_trigger=math.nan),
                                       dict(wait_time=-1.), dict(wait_time=math.nan),
                                       dict(wait_time=math.inf), dict(wait_time=45.)])
def test_invalid_recovery_configuration(parameters):
    with pytest.raises(ValueError):
        DisturbanceRecovery(**parameters)


@pytest.mark.parametrize('turn_only', [False, True])
def test_timed_motion_and_measured_pushes_recover_and_finish_with_native_commands(turn_only):
    p = yaml.safe_load((Path(__file__).parents[1] / 'config/controller_hardware.yaml').read_text())['sta_controller']['ros__parameters']
    trajectory = FigureEight()
    trajectory.align(p['start_x'], p['start_y'], p['start_yaw'])
    recovery = DisturbanceRecovery(
        p['recovery_position_trigger'], p['recovery_heading_trigger'],
        p['recovery_position_tolerance'], p['recovery_heading_tolerance'],
        wait_time=4., ramp_time=p['trajectory_ramp_time'],
        timed_disturbance=True, timed_start=p['timed_disturbance_start'], timed_end=p['timed_disturbance_end'],
        timed_linear_velocity=0. if turn_only else .05, timed_angular_velocity=.4,
        approach_options={'min_v': p['approach_min_linear_velocity']})
    sta = SuperTwisting(.12, .01, .4, .03)
    pose, previous, measured, dt = [.5, .5, 0.], (0., 0.), (0., 0.), 1/30
    pushes, injection_samples = [15., 55.], 0
    injection_target = None
    for index in range(9000):
        if pushes and recovery.reference_elapsed >= pushes[0] and not recovery.active:
            pushes.pop(0)
            pose[0] += .025  # Smaller than the former 8 cm threshold.
        was_active = recovery.active
        stopped = (abs(previous[0]) < .003 and abs(previous[1]) < .02 and
                   abs(measured[0]) < .015 and abs(measured[1]) < .05)
        ref = recovery.update(index*dt, dt, pose, trajectory, trajectory.period, stopped)
        if recovery.command is not None:
            target = recovery.command.v, recovery.command.omega
        else:
            control = sta.update(pose, ref, dt)
            target = control.v, control.omega
        if recovery.injecting:
            injection_samples += 1
            if injection_target is None:
                injection_target = ref
            assert ref == injection_target and not recovery.waiting
        if was_active and not recovery.active:
            sta.reset()
        command = limit_command(*target, *previous, dt, .12, .8, .1, .6, .16, .14)
        assert abs(command.v)+.08*abs(command.omega) <= .14+1e-12
        assert abs(command.v-previous[0]) <= .1*dt+1e-12
        assert abs(command.omega-previous[1]) <= .6*dt+1e-12
        previous = command.v, command.omega
        measured = tuple(int(v*100)/100. for v in previous)
        pose[0] += measured[0]*math.cos(pose[2])*dt
        pose[1] += measured[0]*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+measured[1]*dt)
        if recovery.complete:
            break
    else:
        pytest.fail(f'Combined experiment: progress={recovery.reference_elapsed}, pose={pose}, events={recovery.events[-4:]}')
    assert not pushes and injection_samples == 60
    assert [e['reason'] for e in recovery.events] == [
        'pose_deviation', 'timed_command_disturbance', 'pose_deviation', 'finish_alignment']
    assert all(e['recovered'] for e in recovery.events)
    timed = recovery.events[1]
    assert timed['wait_time_seconds'] == 0. and timed['wait_started_elapsed'] is None
    assert timed['injection_ended_elapsed']-timed['started_elapsed'] == pytest.approx(2.)
    assert timed['peak_heading_error_rad'] > .15
    for event in (recovery.events[0], recovery.events[2]):
        assert event['wait_ended_elapsed']-event['wait_started_elapsed'] == pytest.approx(4.)
    assert recovery.reference_elapsed == trajectory.period
    assert math.hypot(pose[0]-.5, pose[1]-.5) <= p['recovery_position_tolerance']
    assert abs(pose[2]) <= p['recovery_heading_tolerance']


def test_timed_command_is_opt_in_and_does_not_run_after_short_trajectory():
    trajectory = FigureEight()
    for recovery, elapsed, duration in ((DisturbanceRecovery(), 40., trajectory.period),
                                       (DisturbanceRecovery(timed_disturbance=True), 5., 5.)):
        ref = trajectory.sample(elapsed)
        recovery.update(elapsed, 1/30, (ref.x, ref.y, ref.theta), trajectory, duration)
        assert not recovery.timed_fired and not recovery.injecting
        assert not any(e['reason'] == 'timed_command_disturbance' for e in recovery.events)


@pytest.mark.parametrize('parameters', [dict(timed_start=-1.), dict(timed_end=40.),
    dict(timed_end=math.nan), dict(timed_disturbance=True, timed_end=90.), dict(timed_angular_velocity=math.inf),
    dict(timed_disturbance=True, timed_linear_velocity=0., timed_angular_velocity=0.)])
def test_invalid_timed_disturbance_settings(parameters):
    with pytest.raises(ValueError):
        DisturbanceRecovery(**parameters)


def test_latest_recorded_baseline_is_below_more_sensitive_hardware_triggers():
    package = Path(__file__).parents[1]
    path = package.parents[1] / 'hardware_results/sta_20261120T073757_338684Z.csv'
    if not path.exists():
        pytest.skip('Hardware recording is local to the experiment workspace')
    p = yaml.safe_load((package / 'config/controller_hardware.yaml').read_text())['sta_controller']['ros__parameters']
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert math.hypot(float(row['xd'])-float(row['x']), float(row['yd'])-float(row['y'])) < p['recovery_position_trigger']
        assert abs(wrap_angle(float(row['theta_d'])-float(row['theta']))) < p['recovery_heading_trigger']
