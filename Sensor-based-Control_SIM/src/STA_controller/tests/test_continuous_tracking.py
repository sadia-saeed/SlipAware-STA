"""Sustained numerical disturbances, not physical blower validation."""
import math
from pathlib import Path

import pytest
import yaml

from sta_controller.disturbance_recovery import DisturbanceRecovery
from sta_controller.reference_timing import ReferenceTiming
from sta_controller.super_twisting import SuperTwisting, limit_command, wrap_angle
from sta_controller.trajectory import FigureEight


def hardware_parameters():
    path = Path(__file__).parents[1] / 'config/controller_hardware.yaml'
    return yaml.safe_load(path.read_text())['sta_controller']['ros__parameters']


@pytest.mark.parametrize('timed_disturbance', [False, True])
def test_moving_capture_rejoins_under_angular_disturbance_and_finishes_path(timed_disturbance):
    p = hardware_parameters()
    assert p['hold_on_pose_deviation'] is False and p['recovery_wait_time'] == 0.
    trajectory = FigureEight(p['trajectory_amplitude_x'], p['trajectory_amplitude_y'], p['trajectory_frequency'])
    trajectory.align(p['start_x'], p['start_y'], p['start_yaw'])
    recovery = DisturbanceRecovery(
        p['recovery_position_trigger'], p['recovery_heading_trigger'],
        p['recovery_position_tolerance'], p['recovery_heading_tolerance'],
        ramp_time=p['trajectory_ramp_time'], hold_on_pose_deviation=p['hold_on_pose_deviation'],
        rejoin_on_pose_deviation=p['rejoin_on_pose_deviation'],
        wait_time=p['recovery_wait_time'], timed_disturbance=timed_disturbance,
        timed_start=p['timed_disturbance_start'], timed_end=p['timed_disturbance_end'],
        timed_linear_velocity=p['timed_disturbance_linear_velocity'],
        timed_angular_velocity=p['timed_disturbance_angular_velocity'],
        approach_options={'min_v': p['approach_min_linear_velocity']})
    sta = SuperTwisting(p['k11'], p['k12'], p['k21'], p['k22'])
    pose = [p['start_x'], p['start_y'], p['start_yaw']]
    previous, measured, dt = (0., 0.), (0., 0.), 1/30
    history, injection_samples = [], 0
    for index in range(4500):
        elapsed = index*dt
        was_active, last_phase = recovery.active, recovery.reference_elapsed
        was_rejoining = recovery.rejoining
        stopped = (abs(previous[0]) < .003 and abs(previous[1]) < .02 and
                   abs(measured[0]) < .015 and abs(measured[1]) < .05)
        reference = recovery.update(elapsed, dt, pose, trajectory, trajectory.period, stopped)
        if was_rejoining and not recovery.rejoining:
            sta.reset()
            sta.z2 = -recovery.path_capture.angular_bias
        if not was_rejoining and not recovery.rejoining:
            assert recovery.reference_elapsed >= last_phase
        assert not recovery.waiting
        if elapsed < 28.:
            assert not recovery.active
            assert (recovery.command is not None) is recovery.rejoining
            assert recovery.paused_seconds == 0.
            if 8. < elapsed and not was_rejoining and not recovery.rejoining:
                assert recovery.reference_elapsed > last_phase
        if recovery.command is None:
            command = sta.update(pose, reference, dt, integrate_longitudinal=not recovery.rejoining)
            raw = command.v, command.omega
        else:
            raw = recovery.command.v, recovery.command.omega
        if was_active and not recovery.active:
            sta.reset()
        limited = limit_command(*raw, *previous, dt,
                                p['max_linear_velocity'], p['max_angular_velocity'],
                                p['max_linear_acceleration'], p['max_angular_acceleration'],
                                p['wheel_separation'], p['max_wheel_speed'])
        assert abs(limited.v) <= p['max_linear_velocity']
        assert abs(limited.omega) <= p['max_angular_velocity']
        assert abs(limited.v)+.08*abs(limited.omega) <= p['max_wheel_speed']+1e-12
        assert abs(limited.v-previous[0]) <= p['max_linear_acceleration']*dt+1e-12
        assert abs(limited.omega-previous[1]) <= p['max_angular_acceleration']*dt+1e-12
        previous = limited.v, limited.omega
        v, w = (int(value*100)/100. for value in previous)
        disturbance_present = 8. <= elapsed < 28.
        # Persistent angular velocity bias: it remains present after the errors
        # return to tolerance, rather than being removed for a recovery routine.
        if disturbance_present:
            w += .18
        measured = v, w
        error = math.hypot(reference.x-pose[0], reference.y-pose[1])
        history.append((elapsed, error, previous[0], disturbance_present))
        pose[0] += v*math.cos(pose[2])*dt
        pose[1] += v*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+w*dt)
        injection_samples += int(recovery.injecting)
        if recovery.complete:
            break
    else:
        pytest.fail('Continuous tracking experiment did not complete')
    recovered_under_disturbance = [e for e in recovery.tracking_error_events
                                  if e['recovered'] and 8. < e['ended_elapsed'] < 28.]
    assert recovered_under_disturbance
    assert all('rejoined_reference_elapsed' in e for e in recovered_under_disturbance)
    assert all(e['rejoined_reference_elapsed'] > e['departure_reference_elapsed']+1.
               for e in recovered_under_disturbance)
    assert all(not e['reference_held'] and e['wait_time_seconds'] == 0.
               for e in recovery.tracking_error_events)
    assert all(e['reason'] != 'pose_deviation' for e in recovery.events)
    late_disturbance = [row for row in history if 20. <= row[0] < 28.]
    assert max(row[1] for row in late_disturbance) < .04
    assert any(row[2] > 0. and row[3] for row in late_disturbance)
    metrics = recovery.recovery_metrics()
    assert metrics['recovered'] > 0 and metrics['unrecovered'] == 0
    assert metrics['max_recovery_seconds'] < 15.
    assert recovery.reference_elapsed == trajectory.period
    assert trajectory.period == pytest.approx(48.33219467)
    endpoint = trajectory.sample(trajectory.period)
    assert math.hypot(endpoint.x-pose[0], endpoint.y-pose[1]) <= p['recovery_position_tolerance']
    if timed_disturbance:
        assert injection_samples == 60
        assert [e['reason'] for e in recovery.events] == ['timed_command_disturbance', 'finish_alignment']
        event = recovery.events[0]
        assert event['recovered'] and event['wait_time_seconds'] == 0.
        assert event['injection_ended_elapsed']-event['started_elapsed'] == pytest.approx(2.)
    else:
        assert [e['reason'] for e in recovery.events] == ['finish_alignment']
        assert elapsed < 90.


def test_continuous_monitor_does_not_timeout_or_require_rest_during_long_disturbance():
    trajectory = FigureEight()
    recovery = DisturbanceRecovery(hold_on_pose_deviation=False, timeout=1., wait_time=0.)
    for i in range(100):
        elapsed = i*.1
        reference = trajectory.sample(elapsed)
        pose = reference.x+.1, reference.y, reference.theta+.2
        actual = recovery.update(elapsed, .1, pose, trajectory, trajectory.period, stopped=False)
        assert actual == reference
        assert recovery.command is None and not recovery.active and not recovery.waiting
        assert recovery.reference_elapsed == elapsed and recovery.paused_seconds == 0.
    assert len(recovery.tracking_error_events) == 1
    event = recovery.tracking_error_events[0]
    assert not event['recovered'] and not event['reference_held']
    for i in range(6):
        elapsed = 10.+i*.1
        reference = trajectory.sample(elapsed)
        recovery.update(elapsed, .1, (reference.x, reference.y, reference.theta),
                        trajectory, trajectory.period, stopped=False)
    assert event['recovered'] and recovery.tracking_deviation is None


def test_faster_reference_fits_hardware_limits_with_correction_headroom():
    p = hardware_parameters()
    trajectory = FigureEight(frequency=p['trajectory_frequency'])
    timing = ReferenceTiming(p['trajectory_ramp_time'])
    span = trajectory.period+p['trajectory_ramp_time']
    h = span/4096
    refs = [timing.sample(trajectory, i*h, trajectory.period)[0] for i in range(4097)]
    assert max(r.v for r in refs) == pytest.approx(.145344, rel=1e-4)
    assert max(r.v for r in refs) < p['max_linear_velocity']-.03
    assert max(abs(r.omega) for r in refs) < p['max_angular_velocity']
    assert max(r.v+.08*abs(r.omega) for r in refs) < p['max_wheel_speed']
    assert max(abs(b.v-a.v)/h for a, b in zip(refs, refs[1:])) < p['max_linear_acceleration']
    assert max(abs(b.omega-a.omega)/h for a, b in zip(refs, refs[1:])) < p['max_angular_acceleration']


@pytest.mark.parametrize('fraction', [.25, .75])
def test_local_projection_keeps_the_correct_branch_at_the_figure_eight_crossing(fraction):
    trajectory = FigureEight(frequency=.12)
    trajectory.align(.5, .5, 0.)
    phase = fraction*trajectory.period
    point = trajectory.sample(phase)
    projected = trajectory.project_near(point.x, point.y, phase+.3, trajectory.period)
    assert projected == pytest.approx(phase, abs=1e-6)
    other = ((fraction+.5) % 1.)*trajectory.period
    assert abs(projected-other) > 20.


def test_rejoin_target_follows_nearby_path_then_continues_from_rejoined_location_without_rest():
    trajectory = FigureEight(frequency=.12)
    trajectory.align(.5, .5, 0.)
    recovery = DisturbanceRecovery(.015, .15, .005, .05, ramp_time=0.,
                                  hold_on_pose_deviation=False, rejoin_on_pose_deviation=True,
                                  wait_time=0.)
    point = trajectory.sample(10.)
    # Offset normal to the tangent so the nearby projection remains phase 10.
    pose = (point.x-.1*math.sin(point.theta), point.y+.1*math.cos(point.theta), point.theta)
    ref = recovery.update(10., 1/30, pose, trajectory, trajectory.period, stopped=False)
    assert recovery.rejoining and recovery.command.phase == 'rejoin_path' and not recovery.waiting
    assert recovery.reference_elapsed > 10.
    assert recovery.reference_elapsed >= recovery.rejoin_phase_floor
    assert ref.v > 0. and recovery.paused_seconds == 0.
    # The robot gets back onto the curve farther along it while still moving.
    for i in range(1,25):
        phase = 10.+i/30.
        point = trajectory.sample(phase)
        recovery.update(10.+i/30., 1/30, (point.x, point.y, point.theta),
                        trajectory, trajectory.period, stopped=False)
    assert not recovery.rejoining
    event = recovery.tracking_error_events[0]
    assert event['recovered'] and event['rejoined_reference_elapsed'] > 10.4
    assert event['wait_time_seconds'] == 0. and not event['reference_held']
    phase = recovery.reference_elapsed
    point = trajectory.sample(phase+1/30.)
    ref = recovery.update(10.+25/30., 1/30, (point.x, point.y, point.theta),
                          trajectory, trajectory.period, stopped=False)
    assert recovery.reference_elapsed == pytest.approx(phase+1/30., abs=1e-6)
    assert ref.v > 0. and recovery.command is None and not recovery.active


def test_projected_target_preserves_longitudinal_state_and_keeps_angular_adaptation_active():
    trajectory = FigureEight()
    reference = trajectory.sample(10.)
    sta = SuperTwisting(.12, .01, .4, .03)
    sta.z1, sta.z2 = .01, .02
    pose = reference.x+.02, reference.y+.03, reference.theta+.2
    command = sta.update(pose, reference, 1/30., integrate_longitudinal=False)
    assert sta.z1 == command.z1_next == command.z1 == .01
    assert sta.z2 == command.z2_next and sta.z2 != command.z2
    command = sta.update(pose, reference, 1/30.)
    assert command.z1_next != command.z1
