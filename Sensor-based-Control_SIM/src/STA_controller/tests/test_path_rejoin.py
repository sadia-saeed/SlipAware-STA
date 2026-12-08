"""Moving curve-capture checks; elapsed times are synthetic, not blower trials."""
import math

import pytest

from sta_controller.disturbance_recovery import DisturbanceRecovery
from sta_controller.super_twisting import limit_command, wrap_angle
from sta_controller.trajectory import FigureEight


@pytest.mark.parametrize('phase,push', [(5., .05), (12., .15), (24., .35),
    (38., -.15), (48., .15), (12., -.35), (13.1, .15), (39.2, -.15)])
@pytest.mark.parametrize('motor_lag', [0., .25])
def test_captures_nearby_curve_from_both_sides_with_delay_and_measures_time(phase, push, motor_lag):
    trajectory = FigureEight(frequency=.12)
    trajectory.align(.5, .5, 0.)
    reference = trajectory.sample(phase)
    pose = [reference.x-push*math.sin(reference.theta),
            reference.y+push*math.cos(reference.theta), reference.theta+.4]
    recovery = DisturbanceRecovery(.015, .15, .005, .05, wait_time=0.,
        hold_on_pose_deviation=False, rejoin_on_pose_deviation=True,
        approach_options=dict(min_v=.015))
    recovery.segment_start_phase = phase
    previous = actuator = reference.v, reference.omega
    measured, dt = previous, 1/30
    moved = False
    previous_phase = phase
    for i in range(1350):
        stopped = (abs(previous[0]) < .003 and abs(previous[1]) < .02 and
                   abs(measured[0]) < .015 and abs(measured[1]) < .05)
        ref = recovery.update(i*dt, dt, pose, trajectory, trajectory.period, stopped)
        assert recovery.reference_elapsed >= previous_phase
        previous_phase = recovery.reference_elapsed
        if recovery.rejoining:
            assert recovery.reference_elapsed >= recovery.rejoin_phase_floor
        if recovery.tracking_error_events[0]['recovered']:
            break
        assert recovery.command is not None
        raw = recovery.command
        command = limit_command(raw.v, raw.omega, *previous, dt, .18, 1.2, .15, 1., .16, .20)
        assert abs(command.v-previous[0]) <= .15*dt+1e-12
        assert abs(command.omega-previous[1]) <= dt+1e-12
        assert abs(command.v)+.08*abs(command.omega) <= .20+1e-12
        previous = command.v, command.omega
        quantized = tuple(int(v*100)/100. for v in previous)
        actuator = tuple(old+(new-old)*min(1., dt/motor_lag) for old, new in zip(actuator, quantized)) if motor_lag else quantized
        v, w = actuator
        if i*dt < 8.:
            w += .18
        measured = v, w
        moved |= v > .01
        pose[0] += v*math.cos(pose[2])*dt
        pose[1] += v*math.sin(pose[2])*dt
        pose[2] = wrap_angle(pose[2]+w*dt)
    event = recovery.tracking_error_events[0]
    assert event['recovered'] and moved
    assert not event['reference_held'] and event['wait_time_seconds'] == 0.
    assert event['final_position_error_m'] <= .005
    assert event['final_heading_error_rad'] <= .05
    assert event['first_entry_seconds'] <= event['recovery_seconds']
    assert event['recovery_seconds'] < 25.
    assert 'rejoined_reference_pose' in event
    assert recovery.recovery_metrics()['recovered'] == 1
    assert event['first_target_reference_elapsed'] > event['departure_reference_elapsed']


def test_endpoint_projection_does_not_count_as_success_far_from_curve():
    trajectory = FigureEight(frequency=.12)
    recovery = DisturbanceRecovery(.015, .15, .005, .05, wait_time=0.,
        hold_on_pose_deviation=False, rejoin_on_pose_deviation=True, timeout=1.)
    recovery.segment_start_phase = trajectory.period
    point = trajectory.sample(trajectory.period)
    pose = point.x+.3, point.y-.3, point.theta
    recovery.update(0., .1, pose, trajectory, trajectory.period)
    assert recovery.rejoining and not recovery.complete
    assert not recovery.tracking_error_events[0]['recovered']
    with pytest.raises(TimeoutError, match='Path rejoining timed out'):
        recovery.update(1.1, .1, pose, trajectory, trajectory.period)
    assert recovery.recovery_metrics()['unrecovered'] == 1
    assert recovery.recovery_metrics()['mean_recovery_seconds'] is None


def test_feedback_gap_counts_in_recovery_time_but_not_in_band_confirmation():
    trajectory = FigureEight()
    recovery = DisturbanceRecovery(.015, .15, .005, .05, wait_time=0.,
        hold_on_pose_deviation=False, rejoin_on_pose_deviation=True)
    point = trajectory.sample(10.)
    recovery.update(10., 1/30, (point.x+.2, point.y, point.theta), trajectory, trajectory.period)
    recovery.add_feedback_pause(.7)
    for i in range(1, 30):
        point = trajectory.sample(recovery.reference_elapsed+.03)
        recovery.update(10.+i/30, 1/30, (point.x, point.y, point.theta), trajectory, trajectory.period)
        if not recovery.rejoining:
            break
    event = recovery.tracking_error_events[0]
    assert event['recovered']
    assert event['first_entry_seconds'] >= .7
    assert event['recovery_seconds'] >= 1.2
    assert event['feedback_paused_seconds'] == .7


@pytest.mark.parametrize('phase', [10., 13.2, 39.3])
def test_backward_push_never_selects_previously_travelled_curve(phase):
    trajectory = FigureEight(frequency=.12)
    recovery = DisturbanceRecovery(.015, .15, .005, .05, wait_time=0.,
        hold_on_pose_deviation=False, rejoin_on_pose_deviation=True)
    ahead = trajectory.sample(phase+.4)
    # Establish measured progress ahead of the nominal reference clock.
    recovery.update(phase, 1/30, (ahead.x, ahead.y, ahead.theta), trajectory, trajectory.period)
    assert not recovery.rejoining
    completed = recovery.completed_path_phase
    assert completed == pytest.approx(phase+.4, abs=1e-6)
    behind = trajectory.sample(phase-.8)
    assert trajectory.project_near(behind.x, behind.y, phase, trajectory.period) < completed
    recovery.update(phase+1/30, 1/30, (behind.x, behind.y, behind.theta), trajectory, trajectory.period)
    assert recovery.rejoining
    assert recovery.reference_elapsed > completed
    selected = recovery.reference_elapsed
    # A second push towards an older point must not drag the target backwards.
    for i in range(2, 20):
        older = trajectory.sample(phase-1.2)
        recovery.update(phase+i/30, 1/30, (older.x, older.y, older.theta), trajectory, trajectory.period)
        assert recovery.reference_elapsed >= selected
        assert not recovery.tracking_error_events[-1]['recovered']
        selected = recovery.reference_elapsed
